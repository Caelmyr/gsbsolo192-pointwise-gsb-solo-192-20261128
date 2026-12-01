#!/usr/bin/env python3
"""Independent numeric verification for the GSB-192 four-foot load-label route.

Runs the real handlers against the procedural 96x60 sheets and asserts the
joint base balance, the signed card frontier and every batch verdict.
Run: python3 scripts/verify_footload.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trayfolio.frame import Frame, Scene  # noqa: E402
from trayfolio.foot_sheet import build_sheet_assets  # noqa: E402
from trayfolio import footload as fl  # noqa: E402

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"  ::  {detail}" if detail and not condition else ""))
    if not condition:
        FAILURES.append(name)


def frame_for(key):
    asset = build_sheet_assets(key)
    spec = asset["spec"]
    scene = Scene.read({
        "name": spec["name"], "captured_at": spec["captured_at"],
        "orientation": "upright", "light_mode": "reflected",
        "instrument": "foot-code verification", "specimen_kind": "tray-stock",
        "specimen_part": "paper-patch", "mm_per_pixel": 1.0, "notes": spec["notes"],
    }, synthetic=True)
    return Frame(asset["rgb"], asset["valid"], scene)


def call_card(key, options=None):
    return fl.base_load_card(frame_for(key), {**fl.CARD_DEFAULTS, **(options or {})})


def call_recheck(key, guidance, card_result_id="verify-card"):
    return fl.batch_recheck(frame_for(key), {
        **fl.RECHECK_DEFAULTS,
        "load_card": guidance,
        "card_result_id": card_result_id,
    })


# ---------------------------------------------------------------- base sheet
report, arrays = call_card("base")
card = report["card"]
family = report["base_check"]["family"]
check("base A saturated code 20",
      next(r for r in report["feet"] if r["foot"] == "A")["status"] == "saturated"
      and next(r for r in report["feet"] if r["foot"] == "A")["decoded_code"] == 20)
check("base B/C/D missing",
      all(next(r for r in report["feet"] if r["foot"] == k)["status"] == "missing"
          for k in ("B", "C", "D")))
check("base joint feasible", report["decision"]["usable"] is True and family["joint_feasible"])
check("base diagonal a range [2,3]",
      family["a_range_n"] == [2.0, 3.0], str(family["a_range_n"]))
check("base endpoints (2,2,2,2) and (3,1,1,3)",
      family["samples"][0]["forces_n"] == {"A": 2.0, "B": 2.0, "C": 2.0, "D": 2.0}
      and family["samples"][2]["forces_n"] == {"A": 3.0, "B": 1.0, "C": 1.0, "D": 3.0},
      str(family["samples"]))
check("card signed Wmax=8 N at r=0.5",
      card["max_net_load_n"] == 8.0 and card["lateral_half_width"] == 0.5,
      f"{card['max_net_load_n']} / {card['lateral_half_width']}")
check("card exactly on frontier W(1+r)=12 with no slack",
      abs(card["frontier_constant_n"] - 12.0) < 1e-9 and abs(card["frontier_slack_n"]) < 1e-6,
      str((card["frontier_constant_n"], card["frontier_slack_n"])))
check("dense worst-case leg force reaches exactly 6 N",
      abs(card["dense_grid_max_leg_n"] - 6.0) < 1e-6, str(card["dense_grid_max_leg_n"]))
check("arrays are image-shaped with main/support",
      arrays["main"].shape == (60, 96) and arrays["support"].shape == (60, 96)
      and set(["main", "support"]).issubset(arrays))
guidance = report["guidance"]
check("guidance records true origins",
      guidance["origins"] == {"A": [20, 16], "B": [20, 44], "C": [76, 16], "D": [76, 44]},
      str(guidance["origins"]))

# ------------------------------------------------------- conflict comparison
conflict_report, _ = call_card("base_conflict")
check("conflict D code 15 read as 1.5 N interval",
      next(r for r in conflict_report["feet"] if r["foot"] == "D")["force_center_n"] == 1.5
      and next(r for r in conflict_report["feet"] if r["foot"] == "D")["force_high_n"] == 1.55)
check("conflict base has no common distribution -> not signed",
      conflict_report["decision"]["usable"] is False and conflict_report["card"] is None
      and conflict_report["base_check"]["family"]["joint_feasible"] is False,
      conflict_report["decision"]["reason"])

# ------------------------------------------------------------- batch checks
def recheck(key):
    rep, arr = call_recheck(key, guidance)
    return rep, arr


r1, _ = recheck("batch_1")
d1 = r1["derived"]
check("batch1 verdict confirmed", r1["verdict"]["code"] == "confirmed", r1["verdict"]["reason"])
check("batch1 W center 7.6 interval [7.4,7.8]",
      d1["net_load_w_n"]["center"] == 7.6 and d1["net_load_w_n"]["low"] == 7.4
      and d1["net_load_w_n"]["high"] == 7.8, str(d1["net_load_w_n"]))
check("batch1 x center 7/19 ~0.3684 and envelope [1/3, 15/37]",
      abs(d1["lateral_x"]["center"] - 7 / 19) < 1e-4
      and abs(d1["lateral_x"]["low"] - 1 / 3) < 1e-4
      and abs(d1["lateral_x"]["high"] - 15 / 37) < 1e-4, str(d1["lateral_x"]))
check("batch1 reconstructs base (2.5,1.5,1.5,2.5)",
      d1["reconstructed_base_forces_n"] == {"A": 2.5, "B": 1.5, "C": 1.5, "D": 2.5},
      str(d1["reconstructed_base_forces_n"]))
check("batch1 base family consistent", d1["base_family_consistent"] is True)
check("batch1 all leg upper readings <= 6",
      all(item["upper_within_cap"] for item in d1["leg_cap_check"]))

r2, _ = recheck("batch_2")
d2 = r2["derived"]
check("batch2 verdict retreat (x beyond +0.5)", r2["verdict"]["code"] == "retreat",
      r2["verdict"]["reason"])
check("batch2 W still 7.6", d2["net_load_w_n"]["center"] == 7.6)
check("batch2 x envelope [25/39, 27/37] all > 0.5",
      abs(d2["lateral_x"]["low"] - 25 / 39) < 1e-4 and d2["lateral_x"]["low"] > 0.5
      and abs(d2["lateral_x"]["center"] - 13 / 19) < 1e-4, str(d2["lateral_x"]))
check("batch2 legs individually under cap (rule must not decide alone)",
      all(item["upper_within_cap"] for item in d2["leg_cap_check"]))

rc, _ = recheck("batch_1_covered")
dc = rc["derived"]
check("covered C/D reported covered",
      sum(r["status"] == "covered" for r in rc["feet"]) == 2)
check("covered verdict pending supplement", rc["verdict"]["code"] == "pending_supplement",
      rc["verdict"]["reason"])
check("covered left equation k=W(1-x) in [4.6,5.0]",
      dc["k_interval_n"] == [4.6, 5.0], str(dc["k_interval_n"]))
check("covered sees both a card-allowed and an out-of-card witness",
      dc["card_compatible_possible"] is True
      and abs(dc["card_allowed_state_witness"]["w_n"] - 4.6 / 1.5) < 1e-3
      and dc["out_of_card_state_witness"]["w_n"] == 10.0,
      str((dc["card_allowed_state_witness"], dc["out_of_card_state_witness"])))

r4, _ = recheck("batch_4_offset")
d4 = r4["derived"]
check("offset batch verdict retreat despite low W", r4["verdict"]["code"] == "retreat",
      r4["verdict"]["reason"])
check("offset batch W=5.6 [5.4,5.8]",
      d4["net_load_w_n"]["center"] == 5.6 and d4["net_load_w_n"]["low"] == 5.4
      and d4["net_load_w_n"]["high"] == 5.8, str(d4["net_load_w_n"]))
check("offset batch x envelope [23/29,25/27] ~[0.793,0.926]",
      abs(d4["lateral_x"]["center"] - 6 / 7) < 1e-4
      and abs(d4["lateral_x"]["low"] - 23 / 29) < 1e-4
      and abs(d4["lateral_x"]["high"] - 25 / 27) < 1e-4, str(d4["lateral_x"]))

# ------------------------------------------------------------- registry wiring
from trayfolio.operations import TOOLS, compute  # noqa: E402
check("operations registered", "foot-card" in TOOLS and "foot-recheck" in TOOLS)
check("tool arities are single-capture",
      TOOLS["foot-card"].minimum == 1 and TOOLS["foot-card"].maximum == 1
      and TOOLS["foot-recheck"].minimum == 1 and TOOLS["foot-recheck"].maximum == 1)

print()
if FAILURES:
    print(f"{len(FAILURES)} CHECK(S) FAILED: {FAILURES}")
    sys.exit(1)
print("ALL FOOT-LOAD CHECKS PASSED")
