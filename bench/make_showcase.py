#!/usr/bin/env python3
"""Render a 5x5 contact sheet comparing rembg vs rmbg.blood cutouts, bokeh+decon, and |alpha diff| x10."""
import re
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "bench" / "assets"
REF_DIR = ROOT / "bench" / "ref_masks" / "photos"
OUT_IMG = ROOT / "bench" / "results" / "showcase_contact_sheet.png"
BIN = ROOT / "rmbg.blood"
MODEL = ROOT / "weights" / "isnet-general-use.fp16.rmbg"

TMP = Path("/tmp/rmbg_showcase")
(TMP / "cut").mkdir(parents=True, exist_ok=True)
(TMP / "alpha").mkdir(parents=True, exist_ok=True)
(TMP / "bokeh").mkdir(parents=True, exist_ok=True)

photos = sorted(ASSETS.glob("0*.jpg"))

# Run rmbg.blood transparent + raw alpha batch
res1 = subprocess.run([
    str(BIN), "--model", str(MODEL), "--in", str(ASSETS),
    "--out", str(TMP / "cut"), "--raw-alpha-dir", str(TMP / "alpha"),
], check=True, capture_output=True, text=True)
gpu_times = {}
for line in res1.stdout.splitlines():
    m = re.match(r"^(\S+)\s+.*gpu=([0-9.]+)ms", line)
    if m:
        gpu_times[m.group(1)] = float(m.group(2))

# Run rmbg.blood studio bokeh + foreground decontamination batch
subprocess.run([
    str(BIN), "--model", str(MODEL), "--in", str(ASSETS),
    "--out", str(TMP / "bokeh"), "--bg", "blur:14", "--decontaminate",
], check=True, capture_output=True, text=True)

def make_checker(w, h, tile=14):
    yy, xx = np.indices((h, w))
    c = ((xx // tile + yy // tile) % 2 == 0)
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[c] = (232, 232, 236)
    bg[~c] = (186, 190, 198)
    return bg

def fit_contain(im, cw, ch, pad=4):
    iw, ih = im.size
    scale = min((cw - pad * 2) / iw, (ch - pad * 2) / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    r = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (cw, ch), (24, 26, 30))
    canvas.paste(r, ((cw - nw) // 2, (ch - nh) // 2))
    return canvas

def over_checker(rgb_arr, alpha_arr):
    h, w = alpha_arr.shape
    chk = make_checker(w, h, tile=max(8, min(w, h) // 28)).astype(np.float32)
    a = (alpha_arr.astype(np.float32) / 255.0)[:, :, None]
    out = rgb_arr.astype(np.float32) * a + chk * (1.0 - a)
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8), mode="RGB")

def diff_heatmap(diff_u8):
    # |pred - ref| * 10 mapped to black -> blue -> cyan -> yellow -> red
    v = np.clip(diff_u8.astype(np.float32) * 10.0 / 255.0, 0.0, 1.0)
    r = np.clip(v * 3.0 - 1.0, 0.0, 1.0)
    g = np.clip(np.where(v < 0.5, v * 2.0, 2.0 - v * 2.0), 0.0, 1.0)
    b = np.clip(1.0 - v * 2.5, 0.0, 1.0) * np.clip(v * 8.0, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=2) * 255.0
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), mode="RGB")

try:
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    font_b = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 16)
except Exception:
    font = ImageFont.load_default()
    font_b = font

CW, CH = 320, 240
HDR_H = 44
LBL_W = 245
COLS = 5
W_ALL = LBL_W + COLS * CW
H_ALL = HDR_H + len(photos) * CH
sheet = Image.new("RGB", (W_ALL, H_ALL), (18, 20, 24))
draw = ImageDraw.Draw(sheet)

headers = [
    "Original",
    "rembg CPU (checker)",
    "rmbg.blood (checker)",
    "rmbg.blood bokeh+decon",
    "|alpha diff| x10",
]
draw.text((12, 13), "rmbg.blood vs rembg", fill=(235, 238, 244), font=font_b)
for c, htxt in enumerate(headers):
    x = LBL_W + c * CW + 12
    draw.text((x, 14), htxt, fill=(195, 202, 214), font=font)

for row, p in enumerate(photos):
    y = HDR_H + row * CH
    orig = Image.open(p).convert("RGB")
    ow, oh = orig.size
    orig_arr = np.asarray(orig, dtype=np.uint8)
    ref_a = np.asarray(Image.open(REF_DIR / (p.stem + ".png")).convert("L"), dtype=np.uint8)
    pred_a = np.asarray(Image.open(TMP / "alpha" / (p.stem + ".png")).convert("L"), dtype=np.uint8)
    bokeh = Image.open(TMP / "bokeh" / (p.stem + ".png")).convert("RGB")

    diff = np.abs(pred_a.astype(np.int16) - ref_a.astype(np.int16)).astype(np.uint8)
    mae = float(diff.mean()) / 255.0
    inter = float(np.logical_and(pred_a >= 128, ref_a >= 128).sum())
    union = float(np.logical_or(pred_a >= 128, ref_a >= 128).sum())
    iou = inter / union if union > 0 else 1.0
    gms = gpu_times.get(p.name, 0.0)

    # Row label panel
    draw.rectangle((0, y, LBL_W - 1, y + CH - 1), fill=(26, 29, 34))
    draw.text((12, y + 66), p.name, fill=(240, 242, 246), font=font)
    draw.text((12, y + 92), f"{ow}x{oh}", fill=(165, 174, 188), font=font)
    draw.text((12, y + 118), f"IoU: {iou:.5f}", fill=(120, 224, 160), font=font)
    draw.text((12, y + 142), f"MAE: {mae:.5f}", fill=(170, 200, 245), font=font)
    draw.text((12, y + 166), f"GPU: {gms:.1f} ms", fill=(240, 204, 130), font=font)

    tiles = [
        orig,
        over_checker(orig_arr, ref_a),
        over_checker(orig_arr, pred_a),
        bokeh,
        diff_heatmap(diff),
    ]
    for c, tim in enumerate(tiles):
        cell = fit_contain(tim, CW, CH)
        sheet.paste(cell, (LBL_W + c * CW, y))

    print(f"row {row}: {p.name} IoU={iou:.5f} MAE={mae:.5f} GPU={gms:.2f}ms")

OUT_IMG.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUT_IMG)
print(f"Saved {OUT_IMG} ({sheet.size[0]}x{sheet.size[1]}, {OUT_IMG.stat().st_size} bytes)")
