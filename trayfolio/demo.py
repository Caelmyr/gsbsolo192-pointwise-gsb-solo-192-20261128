"""Procedural marked tray layouts and separate lid witness receipts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene


WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "trayfolio-lid-s12-v1"
TRAINING_LABEL = "S-12 · Loading lanes and lid contact receipts"


def tray_photo(index):
    y, x = np.indices((HEIGHT, WIDTH))
    chart = np.full((HEIGHT, WIDTH, 3), [55, 63, 60], dtype=float)
    sheet = (x >= 42) & (x <= 427) & (y >= 39) & (y <= 248)
    grain = 2.1 * np.sin(x / 12) + 3.3 * np.cos((x + y) / 17) + 2 * np.cos(y / 15)
    chart[sheet] = [207, 203, 193]
    chart[sheet] += grain[sheet, None]
    if index == 0:
        tray = (x >= 137) & (x <= 325) & (y >= 137) & (y <= 206)
        chart[tray] = [165, 160, 146]
        for left in (167,231,295):
            outline = (abs(x-left) <= 9) & (abs(y-152) <= 9)
            chart[outline] = [112, 105, 92]
    else:
        marks = ((1,0),(1,0),(0,1),(1,0)) if index == 1 else ((1,0),(0,1),(0,1),(1,0))
        for py, flags in zip((87,109,169,193),marks):
            for px,flag in zip((167,295),flags):
                tile=(abs(x-px)<=5)&(abs(y-py)<=4)
                chart[tile]=[110,109,103]
                chart[(x==px)&(y==py)]=[46,187,59] if flag else [131,128,122]
    dark = (x - 79) ** 2 + (y - 188) ** 2 < 70
    chart[dark] = [64, 65, 58]
    for col, color in ((76, [53, 101, 152]), (387, [163, 91, 61]), (409, [101, 140, 114])):
        chart[(abs(x - col) < 8) & (y >= 52) & (y <= 61)] = color
    result = Image.fromarray(np.rint(chart.clip(0, 255)).astype(np.uint8))
    draw = ImageDraw.Draw(result)
    draw.text((85, 49), "S-12 / NATIVE TRAY TRIAL", fill=(69, 73, 60))
    draw.text((105, 220), "LOADING LANES   /   LID WITNESS RECEIPTS", fill=(69, 73, 60))
    return np.asarray(result)


def survey_frames():
    when = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)
    labels = ("S-12 · Original tray layout", "S-12 · Common dock receipt",
              "S-12 · Split dock receipt", "S-12 · Tray stock reference")
    frames = []
    for index, name in enumerate(labels):
        native = np.ones((HEIGHT, WIDTH), dtype=bool)
        if index in (1, 2):
            native[226:230, 61 + index * 13:73 + index * 13] = False
        scene = Scene.read({
            "name":name, "captured_at":(when + timedelta(minutes=index * 5)).isoformat(),
            "orientation":"upright", "light_mode":"reflected", "instrument":"S-12 tray receipt camera",
            "specimen_kind":"tray-layout" if index == 0 else "lid-receipt" if index < 3 else "tray-stock",
            "specimen_part":"tray-field", "mm_per_pixel":.1,
            "notes":"Procedural loading locations and separate pose-by-pose lid impressions.",
        }, synthetic=True)
        frames.append(Frame(tray_photo(index),native,scene))
    return frames
