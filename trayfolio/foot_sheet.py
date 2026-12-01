"""Procedural 96x60 four-foot pressure-code training sheets.

These are the original images for the GSB-192 tray load-label route.  Each foot
origin carries a lossless grey code cell whose centre pixel equals the true
original grey code (one code = 0.10 N per the workbook calibration), surrounded
by a registered ring marker.  A red ring flags a saturated endpoint reading;
feet without a stamp are the points that were not photographed; an opaque
cover swatch plus a False detector-support rectangle represents an independent
cover hiding a point.
"""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .footload import (
    DEFAULT_ORIGINS,
    MARKER_RING_RGB,
    SATURATION_RING_RGB,
    GRID_HEIGHT,
    GRID_WIDTH,
)

PAPER_RGB = np.array((216, 209, 192), dtype=float)
BORDER_RGB = (122, 112, 92)
INK_RGB = (74, 68, 54)
COVER_FILL_RGB = (110, 118, 130)
COVER_EDGE_RGB = (66, 74, 88)

RING = 4
CELL = 1
COVER_HALF = 8


def _paper_background():
    y, x = np.indices((GRID_HEIGHT, GRID_WIDTH))
    grain = (1.7 * np.sin(x / 3.1) + 1.3 * np.cos((x + y) / 5.7)
             + 0.9 * np.sin(y / 2.3) + 0.6 * np.cos(x * 1.7 + y * 0.9))
    canvas = np.broadcast_to(PAPER_RGB, (GRID_HEIGHT, GRID_WIDTH, 3)).copy()
    canvas += grain[..., None]
    return np.rint(canvas.clip(0, 255)).astype(np.uint8)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - older Pillow
        return ImageFont.load_default()


def draw_stamp(draw, x, y, code, saturated):
    ring = tuple(int(v) for v in (SATURATION_RING_RGB if saturated else MARKER_RING_RGB))
    draw.rectangle([x - RING, y - RING, x + RING, y + RING], outline=ring, width=1)
    if code is not None:
        grey = int(max(0, min(255, round(code))))
        draw.rectangle([x - CELL, y - CELL, x + CELL, y + CELL], fill=(grey, grey, grey))


def render_foot_sheet(*, codes, saturated=(), covered=(), title="",
                      footer="0.10 N / CODE"):
    """Render one original pressure sheet.

    ``codes`` maps every foot in A..D to an integer code or ``None`` when the
    foot has no impression.  ``saturated`` and ``covered`` are iterables of
    foot names.  Returns ``(rgb uint8 HxWx3, valid bool HxW)``.  The measurement
    grid itself stays free of printed titles so the registered origins are never
    obscured; sheet identity lives in the capture metadata.
    """
    rgb = _paper_background()
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, GRID_WIDTH - 1, GRID_HEIGHT - 1], outline=BORDER_RGB, width=1)
    if title:
        draw.text((3, 2), title, fill=INK_RGB, font=_font(11))
    if footer:
        draw.text((3, GRID_HEIGHT - 8), footer, fill=INK_RGB, font=_font(9))

    saturated = set(saturated)
    covered = set(covered)
    for foot, origin in DEFAULT_ORIGINS.items():
        x, y = origin
        has_impression = codes.get(foot) is not None or foot in saturated
        if foot in covered:
            # Draw the underlying stamp first so the cover visibly hides it.
            if has_impression:
                draw_stamp(draw, x, y, codes.get(foot), foot in saturated)
            draw.rectangle([x - COVER_HALF, y - COVER_HALF, x + COVER_HALF, y + COVER_HALF],
                           fill=COVER_FILL_RGB, outline=COVER_EDGE_RGB, width=1)
            draw.line([(x - COVER_HALF + 2, y - COVER_HALF + 2),
                       (x + COVER_HALF - 2, y + COVER_HALF - 2)], fill=COVER_EDGE_RGB, width=1)
            draw.line([(x + COVER_HALF - 2, y - COVER_HALF + 2),
                       (x - COVER_HALF + 2, y + COVER_HALF - 2)], fill=COVER_EDGE_RGB, width=1)
        elif has_impression:
            # A foot with no code and no saturation cue is an unphotographed point:
            # leave the paper completely blank at the registered origin.
            draw_stamp(draw, x, y, codes.get(foot), foot in saturated)

    valid = np.ones((GRID_HEIGHT, GRID_WIDTH), dtype=bool)
    for foot in covered:
        x, y = DEFAULT_ORIGINS[foot]
        valid[max(0, y - COVER_HALF):min(GRID_HEIGHT, y + COVER_HALF + 1),
               max(0, x - COVER_HALF):min(GRID_WIDTH, x + COVER_HALF + 1)] = False
    return np.asarray(image), valid


def png_bytes(image):
    out = BytesIO()
    Image.fromarray(image).save(out, format="PNG")
    return out.getvalue()


def support_png_bytes(valid):
    return png_bytes((valid.astype(np.uint8) * 255))


#: The exact scenario sheets from the task brief.
SCENARIO_SHEETS = {
    "base": {
        "name": "FB-00 底托原压纸 · A码20饱和 · B/C/D原缺",
        "codes": {"A": 20, "B": None, "C": None, "D": None},
        "saturated": ("A",),
        "covered": (),
        "captured_at": "2026-11-30T10:00:00+00:00",
        "notes": "Empty 8 N base tray pressure sheet at the registered 96x60 grid. "
                 "A=(20,16) original code 20 flagged saturated (>=2.0 N); B=(20,44), "
                 "C=(76,16), D=(76,44) have no photographed impression.",
    },
    "base_conflict": {
        "name": "FB-01 底托对照图 · A饱和20 · D实拍码15 · B/C缺",
        "codes": {"A": 20, "B": None, "C": None, "D": 15},
        "saturated": ("A",),
        "covered": (),
        "captured_at": "2026-11-30T10:20:00+00:00",
        "notes": "Base comparison sheet with D=(76,44) actually read at code 15 (1.50 N). "
                 "The D read conflicts with the A-saturated moment balance (D must equal A >= 2 N); "
                 "the card route must refuse to sign this variant.",
    },
    "batch_1": {
        "name": "FB-10 试件回照一 · 码 A37 B27 C41 D51",
        "codes": {"A": 37, "B": 27, "C": 41, "D": 51},
        "saturated": (),
        "covered": (),
        "captured_at": "2026-12-01T08:30:00+00:00",
        "notes": "First mounted specimen re-photograph, all four unsaturated original codes. "
                 "Derived centre state W=7.6 N, x=+0.368.",
    },
    "batch_2": {
        "name": "FB-11 试件回照二 · 码 A31 B21 C47 D57",
        "codes": {"A": 31, "B": 21, "C": 47, "D": 57},
        "saturated": (),
        "covered": (),
        "captured_at": "2026-12-01T09:10:00+00:00",
        "notes": "Second specimen re-photograph; same net load W=7.6 N but lateral x=+0.684, "
                 "outside the signed +/-0.50 window.",
    },
    "batch_1_covered": {
        "name": "FB-12 回照一自带罩版 · C/D被独立罩遮住",
        "codes": {"A": 37, "B": 27, "C": 41, "D": 51},
        "saturated": (),
        "covered": ("C", "D"),
        "captured_at": "2026-12-01T09:25:00+00:00",
        "notes": "The FB-10 sheet re-shot with an independent cover hiding C=(76,16) and D=(76,44); "
                 "only the left pair is readable, so W and x stay under-identified -> pending supplement.",
    },
    "batch_4_offset": {
        "name": "FB-13 较轻偏位试件 · 码 A27 B17 C41 D51",
        "codes": {"A": 27, "B": 17, "C": 41, "D": 51},
        "saturated": (),
        "covered": (),
        "captured_at": "2026-12-01T10:00:00+00:00",
        "notes": "Lighter but strongly laterally offset specimen: W=5.6 N, x=+0.857; legs stay under the "
                 "6 N cap but the position is outside the signed card window.",
    },
}


def build_sheet_assets(key):
    spec = SCENARIO_SHEETS[key]
    rgb, valid = render_foot_sheet(
        codes=spec["codes"], saturated=spec["saturated"], covered=spec["covered"])
    return {
        "spec": spec,
        "rgb": rgb,
        "valid": valid,
        "photo_png": png_bytes(rgb),
        "support_png": support_png_bytes(valid),
    }
