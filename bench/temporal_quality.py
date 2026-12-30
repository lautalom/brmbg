#!/usr/bin/env python3
"""Compare two --raw-alpha-dir outputs frame by frame.

IoU and MAE compare the candidate with the reference. Flicker is the mean
absolute alpha change between consecutive frames over pixels where the source
barely moved, so it needs --source (the input video). Frames on either side of
a scene cut have almost no still pixels and drop out on their own.

Requires numpy and pillow; --source also needs ffmpeg and ffprobe.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

EDGE_BAND = 12
STILL_MARGIN = 8


def frames_in(directory):
    found = {}
    for path in Path(directory).glob("frame_*.png"):
        match = re.fullmatch(r"frame_(\d+)\.png", path.name)
        if match:
            found[int(match.group(1))] = path
    if not found:
        sys.exit(f"no frame_*.png in {directory}")
    return [found[i] for i in sorted(found)], sorted(found)


def load(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.int16)


def iou(a, b):
    a, b = a >= 128, b >= 128
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


def source_frames(path, width, height):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height
    while True:
        raw = proc.stdout.read(size)
        if len(raw) < size:
            break
        yield np.frombuffer(raw, np.uint8).reshape(height, width).astype(np.float32)
    proc.wait()


def box_blur(x, r=2):
    n = 2 * r + 1
    padded = np.pad(x, ((r + 1, r), (r + 1, r)), mode="edge")
    s = padded.cumsum(0).cumsum(1)
    return (s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]) / (n * n)


def dilate(mask, r):
    n = 2 * r + 1
    padded = np.pad(mask.astype(np.int32), ((r + 1, r), (r + 1, r)))
    s = padded.cumsum(0).cumsum(1)
    return (s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]) > 0


class Flicker:
    """Alpha change on still pixels, over the whole frame and near the matte edge."""

    def __init__(self):
        self.all = []
        self.edge = []
        self.pops = []

    def add(self, still, prev_alpha, alpha, edge):
        delta = np.abs(alpha - prev_alpha)
        if np.count_nonzero(still) > still.size // 100:
            self.all.append(delta[still].mean())
        band = still & edge
        if np.count_nonzero(band) > 500:
            self.edge.append(delta[band].mean())
            self.pops.append(np.count_nonzero(delta[band] > 32) / np.count_nonzero(band))

    def report(self, name):
        if not self.edge:
            print(f"flicker {name}: no still pixels near the matte edge")
            return
        edge = np.array(self.edge)
        print(
            f"flicker {name}: still-pixel MAE {np.mean(self.all):.3f}  edge-band MAE mean {edge.mean():.3f}"
            f" p95 {np.percentile(edge, 95):.3f}  edge pixels jumping >32 {100 * np.mean(self.pops):.3f}%"
            f"  ({len(edge)} frame pairs)"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate")
    ap.add_argument("reference")
    ap.add_argument("--source", help="input video, enables the flicker measure")
    ap.add_argument("--still-thresh", type=float, default=2.0, help="max blurred luma change (0-255) for a still pixel")
    ap.add_argument("--worst", type=int, default=8)
    ap.add_argument("--csv", help="write per-frame iou,mae")
    args = ap.parse_args()

    cand, ci = frames_in(args.candidate)
    ref, ri = frames_in(args.reference)
    if ci != ri:
        sys.exit(f"frame sets differ: {len(ci)} candidate, {len(ri)} reference")

    height, width = load(ref[0]).shape
    source = source_frames(args.source, width, height) if args.source else None

    ious, maes = [], []
    flicker_c, flicker_r = Flicker(), Flicker()
    prev = None
    for cpath, rpath in zip(cand, ref):
        c, r = load(cpath), load(rpath)
        ious.append(iou(c, r))
        maes.append(np.abs(c - r).mean())
        if source is not None:
            luma = box_blur(next(source))
            if prev is not None:
                prev_luma, prev_c, prev_r = prev
                # Still means nothing nearby moved either, which keeps the flat
                # insides of panning objects out of the measure.
                still = ~dilate(np.abs(luma - prev_luma) > args.still_thresh, STILL_MARGIN)
                # One band for both sides, taken from the reference, so they compare.
                soft = ((r > 12) & (r < 243)) | ((prev_r > 12) & (prev_r < 243))
                edge = dilate(soft, EDGE_BAND)
                flicker_c.add(still, prev_c, c, edge)
                flicker_r.add(still, prev_r, r, edge)
            prev = (luma, c, r)

    ious, maes = np.array(ious), np.array(maes)
    print(f"frames {len(ious)}")
    print(
        f"IoU mean {ious.mean():.4f}  median {np.median(ious):.4f}  p5 {np.percentile(ious, 5):.4f}"
        f"  min {ious.min():.4f}"
    )
    print("worst " + "  ".join(f"{ci[i]}:{ious[i]:.3f}" for i in np.argsort(ious)[: args.worst]))
    print(f"MAE mean {maes.mean():.3f}  max {maes.max():.3f}")
    if source is not None:
        flicker_c.report("candidate")
        flicker_r.report("reference")
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("frame,iou,mae\n")
            for i, a, b in zip(ci, ious, maes):
                f.write(f"{i},{a:.5f},{b:.4f}\n")


if __name__ == "__main__":
    main()
