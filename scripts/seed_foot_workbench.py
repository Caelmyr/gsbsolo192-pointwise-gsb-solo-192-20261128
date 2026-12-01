#!/usr/bin/env python3
"""Seed the GSB-192 four-foot load-label workbench through the real TrayFolio API.

Creates (or reuses) one survey in TRAYFOLIO_DATA (default /workspace/data),
imports the six procedural 96x60 original sheets, records the four true origins
as spots, saves Native lid contact rows for the front/back foot rows, saves the
signed load card via the existing Save finding route, signs it in the existing
review entry, saves the D=15 conflict refusal and runs the four batch rechecks
with their confirm / retreat / pending review decisions.

Run: python3 scripts/seed_foot_workbench.py
"""
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trayfolio.web import create_app  # noqa: E402
from trayfolio.foot_sheet import SCENARIO_SHEETS, build_sheet_assets  # noqa: E402
from trayfolio.footload import CARD_DEFAULTS, FOOT_ORDER  # noqa: E402

DATA_ROOT = os.environ.get("TRAYFOLIO_DATA", str(ROOT / "data"))
SUMMARY_PATH = ROOT / "footload_seed_summary.json"
SURVEY_TITLE = "GSB-192 · 四脚样品托盘载荷标牌与批次复核"
SURVEY_LOCATION = "TrayFolio foot-code bench · 96x60 calibrated grid · branch gsb_solo_192_19"
REVIEWER = "TF-192 bench"

SHEET_KEYS = ["base", "base_conflict", "batch_1", "batch_2", "batch_1_covered", "batch_4_offset"]

ORIGIN_SPOT_NOTES = {
    "A": "真原点 A 左前 (20,16)；底托图原码20且饱和（≥2.0 N 下限）。",
    "B": "真原点 B 左后 (20,44)；底托图该脚原缺（未拍到），留缺。",
    "C": "真原点 C 右前 (76,16)；底托图该脚原缺（未拍到），留缺。",
    "D": "真原点 D 右后 (76,44)；底托图该脚原缺（未拍到），留缺。",
}


def main():
    app = create_app(data_root=DATA_ROOT)
    client = app.test_client()
    summary = {"data_root": DATA_ROOT, "survey": None, "captures": {}, "results": {}, "reviews": []}

    # ---- survey (idempotent by title) -------------------------------------
    workspaces = client.get("/api/workspaces").get_json()["workspaces"]
    survey = next((w for w in workspaces if w["title"] == SURVEY_TITLE), None)
    if survey is None:
        resp = client.post("/api/workspaces", json={"title": SURVEY_TITLE, "location": SURVEY_LOCATION})
        assert resp.status_code == 201, resp.get_data(as_text=True)
        survey = resp.get_json()
        print(f"Created survey {survey['id']}")
    wid = survey["id"]
    summary["survey"] = {"id": wid, "title": SURVEY_TITLE}
    print(f"Using survey {wid} · {SURVEY_TITLE}")

    survey_detail = client.get(f"/api/workspaces/{wid}").get_json()
    existing_captures = {c["measurement"]["name"]: c for c in survey_detail["captures"]}

    # ---- captures ----------------------------------------------------------
    capture_ids = {}
    for key in SHEET_KEYS:
        spec = SCENARIO_SHEETS[key]
        if spec["name"] in existing_captures:
            capture = existing_captures[spec["name"]]
            capture_ids[key] = capture["id"]
            summary["captures"][key] = {"id": capture["id"], "name": spec["name"],
                                         "width": capture["width"], "height": capture["height"],
                                         "valid_fraction": capture["valid_fraction"]}
            print(f"Reuse capture {key}: {capture['id']} ({spec['name']})")
            continue
        assets = build_sheet_assets(key)
        form = {
            "name": spec["name"],
            "mm_per_pixel": "1.0",
            "orientation": "upright",
            "light_mode": "reflected",
            "instrument": "TrayFolio foot-code press camera",
            "specimen_kind": "tray-stock",
            "specimen_part": "paper-patch",
            "captured_at": spec["captured_at"],
            "notes": spec["notes"],
            "photo": (io.BytesIO(assets["photo_png"]), f"{key}.png"),
        }
        if key == "batch_1_covered":
            form["support"] = (io.BytesIO(assets["support_png"]), "cover-mask.png")
        resp = client.post(f"/api/workspaces/{wid}/captures", data=form,
                           content_type="multipart/form-data")
        assert resp.status_code == 201, (key, resp.status_code, resp.get_data(as_text=True))
        capture = resp.get_json()
        capture_ids[key] = capture["id"]
        summary["captures"][key] = {"id": capture["id"], "name": spec["name"],
                                     "width": capture["width"], "height": capture["height"],
                                     "valid_fraction": capture["valid_fraction"]}
        print(f"Imported capture {key}: {capture['id']} {capture['width']}x{capture['height']} "
              f"valid={capture['valid_fraction']}")

    base_id = capture_ids["base"]
    conflict_id = capture_ids["base_conflict"]

    # ---- true-origin spots on the base capture ----------------------------
    existing_spots = client.get(f"/api/captures/{base_id}/spots").get_json()["spots"]
    for foot in FOOT_ORDER:
        ox, oy = {"A": (20, 16), "B": (20, 44), "C": (76, 16), "D": (76, 44)}[foot]
        title = f"真原点 {foot} ({ox},{oy}) · { {'A':'左前','B':'左后','C':'右前','D':'右后'}[foot] }"
        if any(s["title"] == title for s in existing_spots):
            continue
        resp = client.post(f"/api/captures/{base_id}/spots", json={
            "title": title, "notes": ORIGIN_SPOT_NOTES[foot], "x": ox, "y": oy, "radius": 0})
        assert resp.status_code == 201, (foot, resp.get_data(as_text=True))
        print(f"Saved origin spot {foot} at ({ox},{oy})")

    # ---- existing Native lid contact row evidence (front + back rows) ------
    existing_results = client.get(f"/api/workspaces/{wid}/results").get_json()["results"]

    def find_result(operation, capture_id, title_contains=None):
        for item in existing_results:
            if item["operation"] == operation and capture_id in item["captures"]:
                if title_contains is None or title_contains in item["report"].get("title", ""):
                    return item
        return None

    def save_measurement(operation, captures, params, label):
        resp = client.post(f"/api/workspaces/{wid}/measure",
                           json={"operation": operation, "captures": captures,
                                 "params": params, "save": True})
        assert resp.status_code == 201, (label, resp.status_code, resp.get_data(as_text=True))
        result = resp.get_json()
        print(f"Saved finding {label}: {result['id']} :: {result['report']['title']}")
        return result

    def review(result_id, status, note):
        detail = client.get(f"/api/results/{result_id}").get_json()
        decision = detail["review"]["decision"]
        if decision and decision["status"] == status and decision["note"] == note \
                and decision["reviewer"] == REVIEWER:
            summary["reviews"].append({"result_id": result_id, "status": status,
                                       "revision": decision["revision"], "note": note})
            print(f"Review {status} already recorded on {result_id}; skip")
            return
        revision = decision["revision"] if decision else 0
        resp = client.post(f"/api/results/{result_id}/review", json={
            "status": status, "revision": revision, "reviewer": REVIEWER, "note": note})
        assert resp.status_code == 201, (status, resp.get_data(as_text=True))
        record = resp.get_json()["record"]
        summary["reviews"].append({"result_id": result_id, "status": status,
                                   "revision": record["revision"], "note": note})
        print(f"Review {status} r{record['revision']} on {result_id}: {note[:80]}")

    # Two ordinary contact rows on the base sheet: front row y=16 (A,C), back y=44 (B,D).
    for row_y, row_name in ((16, "front A/C"), (44, "back B/D")):
        existing = next((item for item in existing_results
                         if item["operation"] == "contact-row" and base_id in item["captures"]
                         and item.get("params", {}).get("row") == row_y), None)
        if existing is None:
            save_measurement("contact-row", [base_id],
                             {"points": [[14, row_y], [82, row_y]], "row": row_y},
                             f"contact-row {row_name}")

    # ---- signed base card --------------------------------------------------
    card_result = find_result("foot-card", base_id, "signed constant label")
    if card_result is None:
        card_result = save_measurement("foot-card", [base_id], dict(CARD_DEFAULTS), "signed load card")
    card_id = card_result["id"]
    card_report = card_result["report"]
    guidance = card_report["guidance"]
    card = card_report["card"]
    summary["results"]["card"] = {"id": card_id, "title": card_report["title"],
                                  "card": card, "base_family": card_report["base_check"]["family"]}
    print(f"CARD -> {card['label_text']}")
    review(card_id, "verified",
           f"签发恒定标牌：最大净载 {card['max_net_load_n']:g} N，连续横位 x∈[{card['lateral_min_x']:g},"
           f"{card['lateral_max_x']:g}]（左线-1/右线+1）。底托可行分担族 "
           f"(a,4-a,4-a,a), a∈{card_report['base_check']['family']['a_range_n']} N；"
           f"最不利族下四角最大 {card['dense_grid_max_leg_n']:g} N≤6，前沿 W(1+r)={card['frontier_constant_n']:g} "
           f"无余量。舍掉的是纯中位宽度：r=0 时可到 12 N；取 r=0.5 换得 ±0.5 托位且 W=8 N 恰在前沿。")

    # ---- conflict comparison (D code 15) -> must refuse --------------------
    conflict_result = find_result("foot-card", conflict_id, "conflict")
    if conflict_result is None:
        conflict_result = save_measurement("foot-card", [conflict_id], dict(CARD_DEFAULTS),
                                           "D=15 conflict base check")
    conflict_id_res = conflict_result["id"]
    summary["results"]["conflict"] = {"id": conflict_id_res,
                                      "usable": conflict_result["report"]["decision"]["usable"],
                                      "reason": conflict_result["report"]["decision"]["reason"]}
    print("CONFLICT ->", conflict_result["report"]["decision"]["reason"])
    review(conflict_id_res, "retake",
           "底托对照图 D 实拍码15（1.50 N，区间1.45–1.55）与 A 饱和码20（≥2.0 N）经力矩平衡要求 "
           "f_D=f_A≥2 N 相冲突；各点单独可读数但无共同底托分担力，按规则不签，退回补拍/核对。")

    # ---- batch rechecks ----------------------------------------------------
    batch_plan = [
        ("batch_1", "verified",
         "FB-10 全四脚码37/27/41/51：实读 W=7.6 N（相容区间7.4–7.8），x=+0.368（区间0.333–0.405），"
         "全部相容 (W,x) 均在卡内（W≤8、|x|≤0.5）；反推底托 (2.5,1.5,1.5,2.5) 落在原族内，确认。"),
        ("batch_2", "retake",
         "FB-11 码31/21/47/57：W=7.6 N 但 x=+0.684（相容0.641–0.730），全部在卡窗 +0.5 之外；"
         "各脚实读最高5.75 N 未超6，但横位由左右受力差与同一 W 推出，仍判退回（试件位置超牌）。"),
        ("batch_1_covered", "note",
         "FB-12 自带罩版 C/D 缺证：仅左对可读，得 W(1-x)∈[4.6,5.0]，既有卡内可能态"
         "（x=-0.5,W≈3.07）也有越界态（x=+0.5,W=10）；按缺证规则待补。同一试件的无罩 FB-10 已确认。"),
        ("batch_4_offset", "retake",
         "FB-13 码27/17/41/51：W=5.6 N（5.4–5.8）较轻，但 x=+0.857（0.793–0.926）远超 ±0.5；"
         "四脚读数均未超上限仍须退回——判定依据是左右差推出的横位对卡范围。"),
    ]
    for key, status, note in batch_plan:
        bid = capture_ids[key]
        result = find_result("foot-recheck", bid)
        if result is None:
            result = save_measurement("foot-recheck", [bid],
                                      {"load_card": guidance, "card_result_id": card_id},
                                      f"recheck {key}")
        rid = result["id"]
        verdict = result["report"]["verdict"]
        derived = result["report"].get("derived", {})
        summary["results"][key] = {
            "id": rid, "verdict": verdict["code"], "label": verdict["label"],
            "reason": verdict["reason"],
            "net_load": derived.get("net_load_w_n"),
            "lateral_x": derived.get("lateral_x"),
            "k_interval": derived.get("k_interval_n"),
        }
        print(f"RECHECK {key} -> {verdict['code']}: {verdict['reason']}")
        review(rid, status, note)

    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSummary written to {SUMMARY_PATH}")
    print("SEED COMPLETE")


if __name__ == "__main__":
    main()
