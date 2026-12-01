"""Four-foot pressure-code load card and batch recheck for the tray load-label route.

The scenario grid is a fixed 96x60 original pressure sheet with four registered
foot points::

    A (left-front)  (20,16)      B (left-back)  (20,44)
    C (right-front) (76,16)      D (right-back) (76,44)

An unsaturated original grey code ``c`` reads ``c * 0.10 N`` with the calibrated
cell range centre +/- 0.05 N.  A saturated stamp reports its endpoint code as a
lower bound only; a point without a stamp is missing and a point hidden by an
independent cover is unsupported detector evidence.

The base tray weighs 8 N with its centre of mass at the centre of the four feet,
so a joint base distribution must be non-negative, sum to 8 N and satisfy both
moment balances.  The signed card then has to keep every foot at or below the
6 N total cap for *every* still-possible base share and every allowed net load
and lateral position.
"""

from collections.abc import Mapping

import numpy as np
from scipy.optimize import linprog

from .values import InputError, integer, sequence, value_range

FOOT_ORDER = ("A", "B", "C", "D")

#: Human-readable direction attached to each registered origin.
FOOT_ROLES = {
    "A": {"role": "left-front", "role_zh": "左前", "origin": [20, 16]},
    "B": {"role": "left-back", "role_zh": "左后", "origin": [20, 44]},
    "C": {"role": "right-front", "role_zh": "右前", "origin": [76, 16]},
    "D": {"role": "right-back", "role_zh": "右后", "origin": [76, 44]},
}

GRID_HEIGHT = 60
GRID_WIDTH = 96
DEFAULT_ORIGINS = {key: list(meta["origin"]) for key, meta in FOOT_ROLES.items()}

#: Workbook calibration of the original grey-code scale.
CODE_STEP_N = 0.10          # one grey code = 0.10 N
CODE_TOLERANCE_N = 0.05     # code centre +/- 0.05 N for an unsaturated read
SATURATION_CODE = 20        # base A endpoint code, flagged saturated -> >= 2 N

BASE_WEIGHT_N = 8.0         # base tray weighed separately
BASE_LEG_CAP_N = 3.0        # workbook: one base foot carries at most 3 N
TOTAL_LEG_CAP_N = 6.0       # normal new-load total per-foot ceiling

#: The fixture coordinate: left foot line = -1 (image x=20), right = +1 (x=76).
LEFT_LINE_X = 20
RIGHT_LINE_X = 76

CARD_DEFAULTS = {
    "origin_a_x": 20, "origin_a_y": 16,
    "origin_b_x": 20, "origin_b_y": 44,
    "origin_c_x": 76, "origin_c_y": 16,
    "origin_d_x": 76, "origin_d_y": 44,
    "code_step_n": CODE_STEP_N,
    "code_tolerance_n": CODE_TOLERANCE_N,
    "base_weight_n": BASE_WEIGHT_N,
    "base_leg_cap_n": BASE_LEG_CAP_N,
    "total_leg_cap_n": TOTAL_LEG_CAP_N,
    "sign_half_width": 0.5,
}

RECHECK_DEFAULTS = {
    "code_step_n": CODE_STEP_N,
    "code_tolerance_n": CODE_TOLERANCE_N,
    "base_weight_n": BASE_WEIGHT_N,
    "base_leg_cap_n": BASE_LEG_CAP_N,
    "total_leg_cap_n": TOTAL_LEG_CAP_N,
}

#: Stamp colours used by the procedural 96x60 training sheets (lossless PNG).
MARKER_RING_RGB = np.array((86, 72, 52), dtype=np.int16)
SATURATION_RING_RGB = np.array((206, 58, 52), dtype=np.int16)
RING_MATCH_TOLERANCE = 32
RING_OFFSET = 4
CELL_HALF = 1

CARD_KIND = "foot-load-card-v1"
VERDICT_CONFIRMED = "confirmed"
VERDICT_RETREAT = "retreat"
VERDICT_PENDING = "pending_supplement"


# ---------------------------------------------------------------------------
# Geometry and original-code reading
# ---------------------------------------------------------------------------

def origins_from_options(options):
    """Resolve the four registered origins from an explicit mapping or scalars."""
    raw = options.get("origins")
    if isinstance(raw, Mapping):
        origins = {}
        for foot in FOOT_ORDER:
            pair = sequence(raw.get(foot), f"Origin {foot}", 2, 2)
            origins[foot] = [
                integer(pair[0], f"Origin {foot} column", 0, 1023),
                integer(pair[1], f"Origin {foot} row", 0, 1023),
            ]
        return origins
    origins = {}
    for foot in FOOT_ORDER:
        prefix = f"origin_{foot.lower()}_"
        origins[foot] = [
            integer(options.get(prefix + "x", DEFAULT_ORIGINS[foot][0]),
                   f"Origin {foot} column", 0, 1023),
            integer(options.get(prefix + "y", DEFAULT_ORIGINS[foot][1]),
                   f"Origin {foot} row", 0, 1023),
        ]
    return origins


def foot_geometry(origins):
    """Normalised fixture coordinates for the registered four-foot rectangle."""
    points = {foot: (int(origins[foot][0]), int(origins[foot][1])) for foot in FOOT_ORDER}
    left_x = float(np.mean([points["A"][0], points["B"][0]]))
    right_x = float(np.mean([points["C"][0], points["D"][0]]))
    front_y = float(np.mean([points["A"][1], points["C"][1]]))
    back_y = float(np.mean([points["B"][1], points["D"][1]]))
    centre_x = (left_x + right_x) / 2.0
    centre_y = (front_y + back_y) / 2.0
    half_x = (right_x - left_x) / 2.0
    half_y = (back_y - front_y) / 2.0
    coords = {}
    for foot in FOOT_ORDER:
        x, y = points[foot]
        lateral = (x - centre_x) / half_x if abs(half_x) > 1e-9 else 0.0
        longitudinal = (y - centre_y) / half_y if abs(half_y) > 1e-9 else 0.0
        coords[foot] = {
            "image_x": x,
            "image_y": y,
            "lateral_x": round(float(lateral), 6),
            "longitudinal_y": round(float(longitudinal), 6),
            "side": "left" if x < centre_x else "right",
            "row": "front" if y < centre_y else "back",
        }
    return {
        "centre_image": [round(centre_x, 3), round(centre_y, 3)],
        "left_line_image_x": left_x,
        "right_line_image_x": right_x,
        "front_row_image_y": front_y,
        "back_row_image_y": back_y,
        "half_span_x_px": half_x,
        "half_span_y_px": half_y,
        "feet": coords,
    }


def _ring_hits(ring_colors, reference, tolerance):
    return sum(1 for color in ring_colors
               if int(np.max(np.abs(color.astype(np.int16) - reference))) <= tolerance)


def read_foot_code(frame, foot, origin, *, step_n=CODE_STEP_N, tolerance_n=CODE_TOLERANCE_N):
    """Read the true original grey code at one registered origin.

    Returns a row dictionary and a boolean stamp mask (the 9x9 stamp box) used
    for the saved evidence overlay.  Status is one of ``read``, ``saturated``,
    ``missing`` (no stamp in the original photo) or ``covered`` (the detector
    support at the origin is absent, e.g. an independent cover).
    """
    x, y = int(origin[0]), int(origin[1])
    height, width = frame.shape
    if not (0 <= x < width and 0 <= y < height):
        raise InputError(f"Origin {foot} ({x},{y}) lies outside the {width}x{height} grid.")
    role = FOOT_ROLES[foot]
    row = {
        "foot": foot,
        "direction": role["role"],
        "direction_zh": role["role_zh"],
        "origin_x": x,
        "origin_y": y,
        "decoded_code": None,
        "status": "missing",
        "centre_rgb": None,
        "ring_median_rgb": None,
        "force_center_n": None,
        "force_low_n": None,
        "force_high_n": None,
        "lower_bound_n": None,
        "calibration": f"unsaturated code c -> {step_n:g}*c N, centre +/- {tolerance_n:g} N",
    }
    stamp_mask = np.zeros((height, width), dtype=bool)

    if not bool(frame.valid[y, x]):
        row["status"] = "covered"
        return row, stamp_mask

    row["centre_rgb"] = [int(v) for v in frame.rgb[y, x]]

    x0, x1 = max(0, x - CELL_HALF), min(width, x + CELL_HALF + 1)
    y0, y1 = max(0, y - CELL_HALF), min(height, y + CELL_HALF + 1)
    cell = frame.rgb[y0:y1, x0:x1]
    cell_support = frame.valid[y0:y1, x0:x1]
    cell_pixels = cell[cell_support]
    if len(cell_pixels) == 0:
        row["status"] = "covered"
        return row, stamp_mask
    median_rgb = np.median(cell_pixels, axis=0)

    ring_colors = []
    for dx, dy in ((-RING_OFFSET, 0), (RING_OFFSET, 0), (0, -RING_OFFSET), (0, RING_OFFSET)):
        rx, ry = x + dx, y + dy
        if 0 <= rx < width and 0 <= ry < height and bool(frame.valid[ry, rx]):
            ring_colors.append(frame.rgb[ry, rx])
    if ring_colors:
        row["ring_median_rgb"] = [int(v) for v in np.median(np.asarray(ring_colors), axis=0)]

    sat_hits = _ring_hits(ring_colors, SATURATION_RING_RGB, RING_MATCH_TOLERANCE)
    mark_hits = _ring_hits(ring_colors, MARKER_RING_RGB, RING_MATCH_TOLERANCE)
    if max(sat_hits, mark_hits) < 2:
        # No code stamp at the registered origin: the point was not recorded.
        return row, stamp_mask

    code = int(round(float(np.mean(median_rgb))))
    row["decoded_code"] = code
    center_n = round(code * step_n, 6)
    stamp_mask[max(0, y - RING_OFFSET):min(height, y + RING_OFFSET + 1),
               max(0, x - RING_OFFSET):min(width, x + RING_OFFSET + 1)] = True

    if sat_hits >= 2 and sat_hits >= mark_hits:
        # The endpoint code is flagged saturated: the true force is at least
        # the code-centre value (code 20 -> 2.0 N).
        row["status"] = "saturated"
        row["force_center_n"] = center_n
        row["force_low_n"] = center_n
        row["force_high_n"] = None
        row["lower_bound_n"] = center_n
    else:
        row["status"] = "read"
        row["force_center_n"] = center_n
        row["force_low_n"] = round(center_n - tolerance_n, 6)
        row["force_high_n"] = round(center_n + tolerance_n, 6)
    return row, stamp_mask


def read_all_feet(frame, origins, *, step_n=CODE_STEP_N, tolerance_n=CODE_TOLERANCE_N):
    rows = []
    selection = np.zeros(frame.shape, dtype=bool)
    for foot in FOOT_ORDER:
        row, mask = read_foot_code(
            frame, foot, origins[foot], step_n=step_n, tolerance_n=tolerance_n)
        rows.append(row)
        selection |= mask
    return rows, selection


# ---------------------------------------------------------------------------
# Joint base-tray distribution
# ---------------------------------------------------------------------------

def _linprog_extremes(rows, geometry, params):
    """Feasible polytope and per-foot [min, max] base share via linear programming."""
    weight = float(params["base_weight_n"])
    leg_cap = float(params["base_leg_cap_n"])
    geom_feet = geometry["feet"]

    equality = [
        [1.0, 1.0, 1.0, 1.0],
        [geom_feet[k]["lateral_x"] for k in FOOT_ORDER],
        [geom_feet[k]["longitudinal_y"] for k in FOOT_ORDER],
    ]
    equality_rhs = [weight, 0.0, 0.0]

    bounds = [(0.0, leg_cap) for _ in FOOT_ORDER]
    for index, row in enumerate(rows):
        status = row["status"]
        if status == "read" and row["force_low_n"] is not None and row["force_high_n"] is not None:
            bounds[index] = (max(bounds[index][0], float(row["force_low_n"])),
                            min(bounds[index][1], float(row["force_high_n"])))
        elif status == "saturated" and row["lower_bound_n"] is not None:
            bounds[index] = (max(bounds[index][0], float(row["lower_bound_n"])),
                            bounds[index][1])
        # missing / covered impose no evidence constraint

    common = dict(A_eq=np.asarray(equality, dtype=float), b_eq=np.asarray(equality_rhs, dtype=float),
                  bounds=bounds, method="highs")
    feasibility = linprog(c=np.zeros(4), **common)
    if not feasibility.success:
        return {"feasible": False, "solver_message": feasibility.message,
                "per_leg_range_n": {k: None for k in FOOT_ORDER}, "bounds": bounds}

    ranges = {}
    for index, foot in enumerate(FOOT_ORDER):
        objective_min = np.zeros(4)
        objective_min[index] = 1.0
        minimum = linprog(c=objective_min, **common)
        objective_max = np.zeros(4)
        objective_max[index] = -1.0
        maximum = linprog(c=objective_max, **common)
        if not (minimum.success and maximum.success):
            return {"feasible": False, "solver_message": "Could not bound a foot share.",
                    "per_leg_range_n": {k: None for k in FOOT_ORDER}, "bounds": bounds}
        ranges[foot] = [round(float(minimum.fun), 5), round(float(-maximum.fun), 5)]
    return {"feasible": True, "solver_message": feasibility.message,
            "per_leg_range_n": ranges, "bounds": bounds}


def symmetric_family(rows, geometry, params, lp_result):
    """Transparent diagonal family for the symmetric four-foot rectangle.

    With the centre of mass at the rectangle centre the two moment balances and
    the total weight imply ``(f_A, f_B, f_C, f_D) = (a, W/2-a, W/2-a, a)``.
    The evidence is intersected as an interval on ``a``.
    """
    weight = float(params["base_weight_n"])
    leg_cap = float(params["base_leg_cap_n"])
    half = weight / 2.0

    # Physical interval from non-negativity and the workbook per-leg cap:
    # f_A=f_D=a <= cap and f_B=f_C=W/2-a <= cap -> a >= W/2-cap.
    a_lo = max(0.0, half - leg_cap)
    a_hi = min(half, leg_cap)

    evidence = []
    for row in rows:
        foot = row["foot"]
        status = row["status"]
        if status == "read" and row["force_low_n"] is not None:
            lo, hi = float(row["force_low_n"]), float(row["force_high_n"])
            if foot in ("A", "D"):
                interval = (lo, hi)
            else:  # B, C carry half - a
                interval = (half - hi, half - lo)
            evidence.append({"foot": foot, "a_interval_n": [round(interval[0], 4), round(interval[1], 4)]})
            a_lo, a_hi = max(a_lo, interval[0]), min(a_hi, interval[1])
        elif status == "saturated" and row["lower_bound_n"] is not None:
            lo = float(row["lower_bound_n"])
            if foot in ("A", "D"):
                a_lo = max(a_lo, lo)
                evidence.append({"foot": foot, "a_interval_n": [round(lo, 4), round(leg_cap, 4)],
                                 "note": "saturated lower bound"})
            else:
                a_hi = min(a_hi, half - lo)
                evidence.append({"foot": foot, "a_interval_n": [round(half - leg_cap, 4), round(half - lo, 4)],
                                 "note": "saturated opposite-foot relation"})
        # missing / covered: no constraint

    feasible = a_lo <= a_hi + 1e-9
    a_lo, a_hi = round(a_lo, 5), round(a_hi, 5)
    samples = []
    if feasible:
        for label, value in (("lower", a_lo), ("mid", (a_lo + a_hi) / 2.0), ("upper", a_hi)):
            samples.append({
                "endpoint": label,
                "a_n": round(value, 4),
                "forces_n": {
                    "A": round(value, 4),
                    "B": round(half - value, 4),
                    "C": round(half - value, 4),
                    "D": round(value, 4),
                },
            })
    return {
        "formula": "(f_A,f_B,f_C,f_D) = (a, W/2-a, W/2-a, a)",
        "base_weight_n": weight,
        "half_side_total_n": half,
        "a_range_n": [a_lo, a_hi] if feasible else None,
        "evidence_a_intervals": evidence,
        "samples": samples,
        "lp_per_leg_ranges_n": lp_result.get("per_leg_range_n"),
        "joint_feasible": bool(feasible and lp_result["feasible"]),
    }


def joint_base_check(rows, geometry, params):
    lp = _linprog_extremes(rows, geometry, params)
    family = symmetric_family(rows, geometry, params, lp)
    return lp, family


# ---------------------------------------------------------------------------
# Signed card optimisation
# ---------------------------------------------------------------------------

def frontier_constant(family, total_cap_n):
    """W_max*(1+r) <= 4*(cap - max_i f_i^max) for the fixture addition rule."""
    ranges = family["lp_per_leg_ranges_n"]
    if not ranges or any(value is None for value in ranges.values()):
        # Fall back to the symmetric family endpoints.
        a_lo, a_hi = family["a_range_n"]
        half = family["half_side_total_n"]
        maxima = {"A": a_hi, "D": a_hi, "B": half - a_lo, "C": half - a_lo}
    else:
        maxima = {foot: float(ranges[foot][1]) for foot in FOOT_ORDER}
    headroom_per_foot = {foot: round(total_cap_n - maximum, 6) for foot, maximum in maxima.items()}
    binding = min(headroom_per_foot.items(), key=lambda item: item[1])
    constant = 4.0 * binding[1]
    return constant, maxima, headroom_per_foot, [foot for foot, value in headroom_per_foot.items()
                                                if abs(value - binding[1]) < 1e-9]


def build_card(family, params, *, sign_half_width=None):
    total_cap = float(params["total_leg_cap_n"])
    requested_r = value_range(
        sign_half_width if sign_half_width is not None else params.get("sign_half_width", 0.5),
        "Signed lateral half-width", 0.0, 1.0)
    constant, base_maxima, headroom, binding_feet = frontier_constant(family, total_cap)
    w_max = constant / (1.0 + requested_r)
    slack = constant - w_max * (1.0 + requested_r)

    frontier_table = []
    for r in (0.0, 0.125, 0.25, 1.0 / 3.0, 0.5, 0.6, 2.0 / 3.0, 0.75, 1.0):
        frontier_table.append({
            "lateral_half_width_x": round(r, 4),
            "max_net_load_n": round(constant / (1.0 + r), 4),
            "product_w_times_1_plus_r": round(constant, 4),
            "signed": abs(r - requested_r) < 1e-9,
        })

    # Exhaustive corner + dense check over the base family, W and x.
    a_lo, a_hi = family["a_range_n"]
    half = family["half_side_total_n"]
    grid_max = 0.0
    grid_arg = None
    for a in np.linspace(a_lo, a_hi, 11):
        base = {"A": a, "B": half - a, "C": half - a, "D": a}
        for w in np.linspace(0.0, w_max, 21):
            for x in np.linspace(-requested_r, requested_r, 21):
                loads = {
                    "A": base["A"] + w * (1.0 - x) / 4.0,
                    "B": base["B"] + w * (1.0 - x) / 4.0,
                    "C": base["C"] + w * (1.0 + x) / 4.0,
                    "D": base["D"] + w * (1.0 + x) / 4.0,
                }
                for foot, force in loads.items():
                    if force > grid_max + 1e-12:
                        grid_max = float(force)
                        grid_arg = {"foot": foot, "a_n": round(float(a), 4),
                                    "w_n": round(float(w), 4), "x": round(float(x), 4)}
    card = {
        "kind": CARD_KIND,
        "max_net_load_n": round(w_max, 4),
        "lateral_half_width": round(requested_r, 4),
        "lateral_min_x": round(-requested_r, 4),
        "lateral_max_x": round(requested_r, 4),
        "lateral_interval": f"[{ -requested_r:.2f}, +{requested_r:.2f}]",
        "coordinate_convention": "x=0 at the four-foot centre; left foot line x=-1 (image column 20); "
                                 "right foot line x=+1 (image column 76)",
        "fixture_addition_per_left_foot_n": "W*(1-x)/4",
        "fixture_addition_per_right_foot_n": "W*(1+x)/4",
        "per_leg_total_cap_n": total_cap,
        "base_weight_n": float(params["base_weight_n"]),
        "base_leg_cap_n": float(params["base_leg_cap_n"]),
        "safety_frontier": "W_max*(1+r) = 4*(6 - max possible base share)",
        "frontier_constant_n": round(constant, 4),
        "frontier_slack_n": round(slack, 8),
        "base_share_max_n": {k: round(v, 4) for k, v in base_maxima.items()},
        "leg_headroom_n": {k: round(v, 4) for k, v in headroom.items()},
        "binding_feet": binding_feet,
        "dense_grid_max_leg_n": round(grid_max, 5),
        "dense_grid_worst_case": grid_arg,
        "label_text": (
            f"MAX NET LOAD {w_max:.1f} N  ·  ALLOWED LATERAL x ∈ [{-requested_r:.2f}, +{requested_r:.2f}]  ·  "
            f"PER-FOOT TOTAL CAP {total_cap:g} N"
        ),
        "tradeoff": (
            f"The signed point ({w_max:.1f} N, r={requested_r:.2f}) lies exactly on the worst-case frontier "
            f"W_max*(1+r)={constant:g}; at r=0 the same base evidence would allow {constant:.0f} N but no lateral "
            f"width, while at r=1 (the full foot-line span) the max load drops to {constant/2:.0f} N. "
            f"Choosing r={requested_r:.2f} therefore keeps a useful {w_max:.1f} N rating and a continuous "
            f"+/-{requested_r:.2f} lateral window without any unused frontier slack."
        ),
    }
    return card, frontier_table


# ---------------------------------------------------------------------------
# Operation handlers
# ---------------------------------------------------------------------------

def _plane_arrays(frame, selection):
    gray = frame.rgb.mean(axis=2).astype(np.float32)
    main = np.where(frame.valid, gray, np.nan).astype(np.float32)
    uncertain = (~frame.valid).astype(bool)
    return {
        "main": main,
        "support": frame.valid.astype(bool),
        "selection": selection.astype(bool),
        "uncertain": uncertain,
    }


def base_load_card(frame, options):
    """Check the possible base shares and sign the single constant load card."""
    opts = {**CARD_DEFAULTS, **options}
    origins = origins_from_options(opts)
    geometry = foot_geometry(origins)
    rows, selection = read_all_feet(
        frame, origins,
        step_n=float(opts["code_step_n"]), tolerance_n=float(opts["code_tolerance_n"]))
    lp, family = joint_base_check(rows, geometry, opts)

    observed = [row for row in rows if row["status"] in ("read", "saturated")]
    missing = [row["foot"] for row in rows if row["status"] in ("missing", "covered")]
    statistics = {
        "grid_width": frame.shape[1],
        "grid_height": frame.shape[0],
        "feet_with_code_read": sum(row["status"] == "read" for row in rows),
        "feet_saturated": sum(row["status"] == "saturated" for row in rows),
        "feet_missing_or_covered": len(missing),
        "joint_base_distribution_feasible": int(family["joint_feasible"]),
    }

    if not family["joint_feasible"]:
        reason = ("The individual foot readings cannot be joined into any non-negative base distribution "
                  "that sums to the weighed 8 N with both moment balances zero; the card is NOT signed.")
        report = {
            "title": "Four-foot load card — base share conflict, no signature",
            "legend": "Original grey codes are read at the registered origins; saturated points give lower bounds "
                      "and missing/covered points stay explicit. A joint balance is required before signing.",
            "feet": rows,
            "geometry": geometry,
            "base_check": {
                "weight_n": float(opts["base_weight_n"]),
                "leg_cap_n": float(opts["base_leg_cap_n"]),
                "lp_feasible": bool(lp["feasible"]),
                "solver_message": lp.get("solver_message"),
                "family": family,
            },
            "card": None,
            "frontier": [],
            "decision": {"usable": False, "signed": False, "outcome": VERDICT_RETREAT, "reason": reason},
            "statistics": statistics | {"signed": 0},
        }
        return report, _plane_arrays(frame, selection)

    card, frontier_table = build_card(family, opts)
    statistics.update({
        "signed": 1,
        "signed_max_net_load_n": card["max_net_load_n"],
        "signed_lateral_half_width": card["lateral_half_width"],
        "frontier_constant_n": card["frontier_constant_n"],
        "worst_case_max_leg_n": card["dense_grid_max_leg_n"],
        "frontier_slack_n": card["frontier_slack_n"],
    })
    guidance = {
        "kind": CARD_KIND,
        "grid": [int(frame.shape[0]), int(frame.shape[1])],
        "orientation": frame.metadata.orientation,
        "source_scale_mm": float(frame.metadata.mm_per_pixel),
        "source_capture_name": frame.metadata.name,
        "origins": origins,
        "geometry": geometry,
        "calibration": {
            "code_step_n": float(opts["code_step_n"]),
            "code_tolerance_n": float(opts["code_tolerance_n"]),
            "saturation_code": SATURATION_CODE,
        },
        "base": {
            "weight_n": float(opts["base_weight_n"]),
            "leg_cap_n": float(opts["base_leg_cap_n"]),
            "side_totals_n": {"left": float(opts["base_weight_n"]) / 2,
                              "right": float(opts["base_weight_n"]) / 2,
                              "front": float(opts["base_weight_n"]) / 2,
                              "back": float(opts["base_weight_n"]) / 2},
            "family": family,
        },
        "card": card,
    }
    report = {
        "title": "Four-foot tray load card — signed constant label",
        "legend": "Joint base-share balance (non-negative, sum 8 N, zero left-right and front-back moments) "
                  "followed by the worst-case 6 N per-foot card optimisation on the verified fixture rule.",
        "feet": rows,
        "geometry": geometry,
        "base_check": {
            "weight_n": float(opts["base_weight_n"]),
            "leg_cap_n": float(opts["base_leg_cap_n"]),
            "lp_feasible": bool(lp["feasible"]),
            "family": family,
            "missing_feet": missing,
        },
        "card": card,
        "frontier": frontier_table,
        "decision": {
            "usable": True,
            "signed": True,
            "outcome": "signed",
            "reason": f"Common base family {family['a_range_n']} N exists; card {card['label_text']}.",
        },
        "guidance": guidance,
        "statistics": statistics,
    }
    return report, _plane_arrays(frame, selection)


def _interval_ratio_range(num_lo, num_hi, den_lo, den_hi):
    corners = (num_lo / den_lo, num_lo / den_hi, num_hi / den_lo, num_hi / den_hi)
    return min(corners), max(corners)


def _classify_full(rows, guide, card, base):
    """Derive W and x from side force differences and the single net-load quantity."""
    calib = guide.get("calibration", {})
    step = float(calib.get("code_step_n", CODE_STEP_N))
    tolerance = float(calib.get("code_tolerance_n", CODE_TOLERANCE_N))
    weight = float(base.get("weight_n", BASE_WEIGHT_N))
    cap = float(guide.get("card", {}).get("per_leg_total_cap_n", TOTAL_LEG_CAP_N))

    intervals = {}
    centers = {}
    for row in rows:
        if row["status"] != "read" or row["force_high_n"] is None:
            return None
        intervals[row["foot"]] = (float(row["force_low_n"]), float(row["force_high_n"]))
        centers[row["foot"]] = float(row["force_center_n"])

    left_c = centers["A"] + centers["B"]
    right_c = centers["C"] + centers["D"]
    total_c = left_c + right_c

    left_lo = intervals["A"][0] + intervals["B"][0]
    left_hi = intervals["A"][1] + intervals["B"][1]
    right_lo = intervals["C"][0] + intervals["D"][0]
    right_hi = intervals["C"][1] + intervals["D"][1]

    w_center = total_c - weight
    w_lo = (left_lo + right_lo) - weight
    w_hi = (left_hi + right_hi) - weight
    delta_center = right_c - left_c
    delta_lo = right_lo - left_hi
    delta_hi = right_hi - left_lo
    if w_lo <= 0:
        return {"error": "The new readings do not leave a positive net load after subtracting the base weight."}
    x_lo, x_hi = _interval_ratio_range(delta_lo, delta_hi, w_lo, w_hi)
    x_center = delta_center / w_center

    side_left_base = float(base.get("side_totals_n", {}).get("left", weight / 2))
    side_right_base = float(base.get("side_totals_n", {}).get("right", weight / 2))
    q_left_center = (left_c - side_left_base) / 2.0   # W(1-x)/4 per left foot
    q_right_center = (right_c - side_right_base) / 2.0

    # Reconstruct the implied base shares and check them against the stored family.
    a_implied = {
        "A": centers["A"] - q_left_center,
        "D": centers["D"] - q_right_center,
        "B": centers["B"] - q_left_center,
        "C": centers["C"] - q_right_center,
    }
    ql_lo, ql_hi = (left_lo - side_left_base) / 2.0, (left_hi - side_left_base) / 2.0
    qr_lo, qr_hi = (right_lo - side_right_base) / 2.0, (right_hi - side_right_base) / 2.0
    a_range_implied = [
        min(intervals["A"][0] - ql_hi, intervals["D"][0] - qr_hi),
        max(intervals["A"][1] - ql_lo, intervals["D"][1] - qr_lo),
    ]
    family_a = base.get("family", {}).get("a_range_n")
    base_consistent = True
    family_overlap = None
    if family_a:
        family_overlap = (max(a_range_implied[0], family_a[0]), min(a_range_implied[1], family_a[1]))
        base_consistent = family_overlap[0] <= family_overlap[1] + 1e-6

    # Informational per-foot cap check — never the sole decision rule.
    leg_cap_check = []
    for row in rows:
        high = row["force_high_n"]
        leg_cap_check.append({
            "foot": row["foot"],
            "force_interval_n": [row["force_low_n"], row["force_high_n"]],
            "total_cap_n": cap,
            "upper_within_cap": bool(high is not None and high <= cap + 1e-9),
        })

    card_w = float(card["max_net_load_n"])
    r = float(card["lateral_half_width"])
    epsilon = 1e-9
    all_within = (w_hi <= card_w + epsilon and x_hi <= r + epsilon and x_lo >= -r - epsilon)
    all_outside = (w_lo > card_w + epsilon or x_lo > r + epsilon or x_hi < -r - epsilon)
    if not base_consistent:
        verdict = VERDICT_PENDING
        reason = ("The new impressions reconstruct a base share outside the card's stored feasible family; "
                  "the original base condition and the new read conflict and the batch must be supplemented.")
    elif all_within:
        verdict = VERDICT_CONFIRMED
        reason = (f"Every compatible (W,x) from the calibrated code ranges lies inside the card "
                  f"(W<= {card_w:g} N, |x|<= {r:g}): W in [{w_lo:.3f},{w_hi:.3f}] N, "
                  f"x in [{x_lo:.3f},{x_hi:.3f}].")
    elif all_outside:
        if w_lo > card_w + epsilon:
            reason = (f"All compatible net loads W in [{w_lo:.3f},{w_hi:.3f}] N exceed the card maximum "
                      f"{card_w:g} N; the measured state is excluded from the card.")
        elif x_lo > r + epsilon:
            reason = (f"All compatible lateral positions x in [{x_lo:.3f},{x_hi:.3f}] lie to the right of the "
                      f"card window x<=+{r:g}; the left-right force difference fixes x independently of the "
                      f"per-foot cap checks.")
        else:
            reason = (f"All compatible lateral positions x in [{x_lo:.3f},{x_hi:.3f}] lie left of the card "
                      f"window x>=-{r:g}.")
        verdict = VERDICT_RETREAT
    else:
        verdict = VERDICT_PENDING
        reason = ("The calibrated uncertainty envelope straddles the card boundary; the read cannot yet decide "
                  "between a card-allowed and an excluded state.")

    derived = {
        "method": "W = (F_A+F_B+F_C+F_D) - 8 N;  x = ((F_C+F_D)-(F_A+F_B)) / W",
        "side_left_total_n": {"center": round(left_c, 4), "low": round(left_lo, 4), "high": round(left_hi, 4)},
        "side_right_total_n": {"center": round(right_c, 4), "low": round(right_lo, 4), "high": round(right_hi, 4)},
        "net_load_w_n": {"center": round(w_center, 4), "low": round(w_lo, 4), "high": round(w_hi, 4)},
        "lateral_x": {"center": round(x_center, 5), "low": round(x_lo, 5), "high": round(x_hi, 5)},
        "fixture_left_per_foot_add_n": round(q_left_center, 4),
        "fixture_right_per_foot_add_n": round(q_right_center, 4),
        "reconstructed_base_forces_n": {k: round(v, 4) for k, v in a_implied.items()},
        "implied_diagonal_a_interval_n": [round(a_range_implied[0], 4), round(a_range_implied[1], 4)],
        "stored_base_family_a_range_n": family_a,
        "base_family_consistent": bool(base_consistent),
        "base_family_overlap_n": [round(family_overlap[0], 4), round(family_overlap[1], 4)] if family_overlap else None,
        "leg_cap_check": leg_cap_check,
    }
    return {"verdict": verdict, "reason": reason, "derived": derived,
            "all_compatible_within_card": bool(all_within),
            "definitively_outside_card": bool(all_outside)}


def _classify_partial(rows, guide, card, base):
    """Missing/covered points: keep the readable side equation and test both ways."""
    weight = float(base.get("weight_n", BASE_WEIGHT_N))
    side_left_base = float(base.get("side_totals_n", {}).get("left", weight / 2))
    side_right_base = float(base.get("side_totals_n", {}).get("right", weight / 2))
    by_foot = {row["foot"]: row for row in rows}
    card_w = float(card["max_net_load_n"])
    r = float(card["lateral_half_width"])

    def side_interval(feet):
        parts = [by_foot[k] for k in feet]
        if any(row["status"] != "read" or row["force_high_n"] is None for row in parts):
            return None
        return (sum(float(row["force_low_n"]) for row in parts),
                sum(float(row["force_high_n"]) for row in parts),
                sum(float(row["force_center_n"]) for row in parts))

    left = side_interval(("A", "B"))
    right = side_interval(("C", "D"))
    missing = [row["foot"] for row in rows if row["status"] in ("missing", "covered")]
    covered = [row["foot"] for row in rows if row["status"] == "covered"]

    if left is not None and right is None:
        l_lo, l_hi, l_c = left
        n_lo, n_hi = l_lo - side_left_base, l_hi - side_left_base
        # W(1-x) = 2 * (left side net contribution)
        k_lo, k_hi = 2.0 * n_lo, 2.0 * n_hi
        equation = "W*(1-x) = 2*((F_A+F_B) - 4 N)"
        inside_witness = {"x": -r, "w_n": round(k_lo / (1.0 + r), 4)}
        edge_w = k_hi / (1.0 - r) if r < 1.0 else float("inf")
        outside_witness = {"x": r, "w_n": round(edge_w, 4)}
        inside_possible = k_lo / (1.0 + r) <= card_w + 1e-9
        outside_forced = not inside_possible
        side_name = "left"
    elif right is not None and left is None:
        r_lo, r_hi, r_c = right
        n_lo, n_hi = r_lo - side_right_base, r_hi - side_right_base
        k_lo, k_hi = 2.0 * n_lo, 2.0 * n_hi
        equation = "W*(1+x) = 2*((F_C+F_D) - 4 N)"
        inside_witness = {"x": r, "w_n": round(k_lo / (1.0 + r), 4)}
        edge_w = k_hi / (1.0 - r) if r < 1.0 else float("inf")
        outside_witness = {"x": -r, "w_n": round(edge_w, 4)}
        inside_possible = k_lo / (1.0 + r) <= card_w + 1e-9
        outside_forced = not inside_possible
        side_name = "right"
    else:
        return {
            "verdict": VERDICT_PENDING,
            "reason": f"Only {len(rows) - len(missing)} of four feet carry readable codes and no complete "
                      "left/right side sum is available; W and x cannot be derived from the current image.",
            "derived": {"missing_feet": missing, "covered_feet": covered},
            "all_compatible_within_card": False, "definitively_outside_card": False,
        }

    if outside_forced:
        verdict = VERDICT_RETREAT
        reason = (f"The readable {side_name} pair forces W beyond the card even at the most favourable card "
                  "position; every compatible state is excluded.")
    elif inside_possible:
        verdict = VERDICT_PENDING
        reason = (f"The {side_name} pair only constrains {equation} with k in [{k_lo:.3f},{k_hi:.3f}] N; "
                  f"a card-allowed state exists ({inside_witness}) and an out-of-card state also exists "
                  f"({outside_witness}); the missing/covered points must be re-photographed.")
    else:
        verdict = VERDICT_PENDING
        reason = "Partial evidence cannot be mapped to the card."

    derived = {
        "method": "Partial side-sum equation because the other pair is missing or covered; x is not identified.",
        "known_side": side_name,
        "missing_feet": missing,
        "covered_feet": covered,
        "side_total_n": {"low": round((left or right)[0], 4), "high": round((left or right)[1], 4),
                         "center": round((left or right)[2], 4)},
        "side_equation": equation,
        "k_interval_n": [round(k_lo, 4), round(k_hi, 4)],
        "card_allowed_state_witness": inside_witness,
        "out_of_card_state_witness": outside_witness,
        "card_compatible_possible": bool(inside_possible),
        "leg_cap_check": [
            {"foot": row["foot"], "force_interval_n": [row["force_low_n"], row["force_high_n"]],
             "total_cap_n": float(card.get("per_leg_total_cap_n", TOTAL_LEG_CAP_N)),
             "upper_within_cap": bool(row["force_high_n"] is not None
                                      and row["force_high_n"] <= float(card.get("per_leg_total_cap_n", 6.0)) + 1e-9)}
            for row in rows if row["status"] == "read"
        ],
    }
    return {"verdict": verdict, "reason": reason, "derived": derived,
            "all_compatible_within_card": False, "definitively_outside_card": outside_forced}


def batch_recheck(frame, options):
    """Re-read a new four-foot impression sheet against a saved load card."""
    opts = {**RECHECK_DEFAULTS, **options}
    guide = options.get("load_card")
    if not isinstance(guide, Mapping) or guide.get("kind") != CARD_KIND:
        raise InputError("Select a saved signed four-foot load card (the foot-card finding) for this recheck.")
    card = guide.get("card")
    base = guide.get("base")
    if not isinstance(card, Mapping) or not isinstance(base, Mapping):
        raise InputError("The saved load card is missing its card or base-condition guidance.")

    expected_grid = guide.get("grid")
    if list(expected_grid) != [int(frame.shape[0]), int(frame.shape[1])]:
        raise InputError("Use the same 96x60 calibrated foot grid as the saved card.")
    if guide.get("orientation") != frame.metadata.orientation:
        raise InputError("Use the same image orientation as the saved card.")
    saved_scale = float(guide.get("source_scale_mm", frame.metadata.mm_per_pixel))
    if abs(saved_scale / float(frame.metadata.mm_per_pixel) - 1.0) > 0.005:
        raise InputError("Use the same calibrated pixel spacing as the saved card.")

    origins_raw = guide.get("origins")
    if not isinstance(origins_raw, Mapping) or set(origins_raw) != set(FOOT_ORDER):
        raise InputError("The saved card does not contain the four registered true origins.")
    origins = {foot: [int(sequence(origins_raw[foot], f"Card origin {foot}", 2, 2)[0]),
                      int(sequence(origins_raw[foot], f"Card origin {foot}", 2, 2)[1])]
               for foot in FOOT_ORDER}

    calib = guide.get("calibration", {})
    rows, selection = read_all_feet(
        frame, origins,
        step_n=float(calib.get("code_step_n", opts["code_step_n"])),
        tolerance_n=float(calib.get("code_tolerance_n", opts["code_tolerance_n"])))

    all_read = all(row["status"] == "read" and row["force_high_n"] is not None for row in rows)
    if all_read:
        verdict_payload = _classify_full(rows, guide, card, base)
    else:
        verdict_payload = _classify_partial(rows, guide, card, base)
    if "error" in verdict_payload:
        raise InputError(verdict_payload["error"])

    verdict_code = verdict_payload["verdict"]
    verdict_labels = {
        VERDICT_CONFIRMED: "confirmed — all compatible (W,x) inside the card",
        VERDICT_RETREAT: "retreat — measurement excludes the card-allowed state",
        VERDICT_PENDING: "pending supplement — missing evidence leaves both outcomes possible",
    }
    statistics = {
        "grid_width": frame.shape[1],
        "grid_height": frame.shape[0],
        "feet_read": sum(row["status"] == "read" for row in rows),
        "feet_saturated": sum(row["status"] == "saturated" for row in rows),
        "feet_missing_or_covered": sum(row["status"] in ("missing", "covered") for row in rows),
        "verdict": verdict_code,
        "net_load_center_n": verdict_payload["derived"].get("net_load_w_n", {}).get("center")
        if isinstance(verdict_payload["derived"].get("net_load_w_n"), dict) else None,
        "lateral_x_center": verdict_payload["derived"].get("lateral_x", {}).get("center")
        if isinstance(verdict_payload["derived"].get("lateral_x"), dict) else None,
        "card_max_net_load_n": card["max_net_load_n"],
        "card_lateral_half_width": card["lateral_half_width"],
    }
    report = {
        "title": "Batch four-foot load recheck against signed card",
        "legend": "New original codes are read at the card's true origins; W and x are derived from the same "
                  "side force sums and the original 8 N base condition, not from per-foot cap flags alone.",
        "feet": rows,
        "card_ref": {
            "card_result_id": options.get("card_result_id"),
            "card_label": card.get("label_text"),
            "card_max_net_load_n": card["max_net_load_n"],
            "card_lateral_half_width": card["lateral_half_width"],
            "source_capture": guide.get("source_capture_name"),
        },
        "derived": verdict_payload["derived"],
        "leg_cap_check": verdict_payload["derived"].get("leg_cap_check", []),
        "verdict": {
            "code": verdict_code,
            "label": verdict_labels[verdict_code],
            "all_compatible_within_card": verdict_payload["all_compatible_within_card"],
            "definitively_outside_card": verdict_payload["definitively_outside_card"],
            "reason": verdict_payload["reason"],
            "review_action": {
                VERDICT_CONFIRMED: "verify",
                VERDICT_RETREAT: "retake",
                VERDICT_PENDING: "note",
            }[verdict_code],
        },
        "decision": {"usable": True, "outcome": verdict_code, "reason": verdict_payload["reason"]},
        "statistics": statistics,
    }
    return report, _plane_arrays(frame, selection)
