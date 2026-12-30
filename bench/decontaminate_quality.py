#!/usr/bin/env python3
"""Measure --decontaminate against a known foreground colour.

Composites textured foregrounds (hair, fur, strands, whiskers, hard and defocused edges, two
colours meeting) over saturated backgrounds, then recovers the foreground colour with the real
Vulkan kernels (bench/decontaminate_hook.c). The network is not involved. Each scene runs with
the true alpha and with a "mask" alpha that is reduced to 1024x1024, blurred and enlarged, to
imitate the model's soft edges.

"previous" is a numpy copy of the kernel before the pyramid estimator (within 1 level of its output).

Errors are in 8-bit levels, over pixels with alpha 5..250: "colour" is the mean absolute error of
the foreground colour, "composite" is the same weighted by alpha (what shows on a new background).

Needs numpy and pillow. Run ./tools/shaders.sh first.
"""
import argparse
import ctypes
import pathlib
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from edge_quality import lowres, matte, texture

ROOT = pathlib.Path(__file__).resolve().parent.parent

COLOURS = {'brown': [110, 80, 55], 'blond': [225, 200, 150], 'dark': [35, 28, 25], 'white': [235, 232, 228],
           'green': [60, 170, 50], 'yellow': [215, 190, 40], 'blue': [60, 110, 220], 'sky': [170, 210, 245],
           'night': [20, 25, 40], 'red': [200, 40, 50], 'gray': [130, 130, 130]}

SCENES = ['hair/brown/green', 'hair/blond/night', 'hair/dark/sky', 'fur/brown/yellow', 'fur/gray/red',
          'hard/two/blue', 'hair/two/red', 'soft/brown/green', 'strand/blond/blue', 'strand/dark/yellow',
          'whisker/white/green', 'whisker/dark/sky']


def strands(W, H, rng, width, n, blur):
    s = 4
    im = Image.new('L', (W * s, H * s), 0)
    d = ImageDraw.Draw(im)
    for _ in range(n):
        x, y, ang = rng.uniform(0, W * s), rng.uniform(0, H * s), rng.uniform(0, 6.28)
        pts = [(x, y)]
        for _ in range(8):
            ang += rng.normal(0, .15)
            x += np.cos(ang) * 40 * s
            y += np.sin(ang) * 40 * s
            pts.append((x, y))
        d.line(pts, fill=255, width=max(1, int(width * s)))
    im = im.resize((W, H), Image.BOX).filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im, np.float32) / 255


def scene(name, W, H):
    rng = np.random.default_rng(sum(map(ord, name)))
    kind, fg_name, bg_name = name.split('/')
    if kind == 'whisker':
        a = strands(W, H, rng, 2.0, 120, .8)
    elif kind == 'strand':
        a = strands(W, H, rng, 5.0, 200, 1.0)
    elif kind == 'soft':
        hard = Image.fromarray((matte('hard', W, H, rng) * 255).astype(np.uint8))
        a = np.asarray(hard.filter(ImageFilter.GaussianBlur(14)), np.float32) / 255
    else:
        a = matte(kind, W, H, rng)
    if fg_name == 'two':
        left = (np.arange(W) < W / 2)[None, :, None]
        fg = np.where(left, texture(H, W, rng, COLOURS['brown'], 70), texture(H, W, rng, COLOURS['blond'], 70))
    else:
        fg = texture(H, W, rng, COLOURS[fg_name], 80)
    bg = texture(H, W, rng, COLOURS[bg_name], 60)
    img = a[..., None] * fg + (1 - a[..., None]) * bg + rng.normal(0, 2, (H, W, 3))
    return (np.ascontiguousarray(np.rint(a * 255).astype(np.uint8)),
            np.ascontiguousarray(np.clip(np.rint(img), 0, 255).astype(np.uint8)), fg.astype(np.float32))


def mask_alpha(au):
    H, W = au.shape
    p = lowres(au.astype(np.float32) / 255, 1)
    q = np.asarray(Image.fromarray(p).resize((W, H), Image.BILINEAR))
    return np.ascontiguousarray(np.rint(np.clip(q, 0, 1) * 255).astype(np.uint8))


def previous(img, au):
    """The old kernel: average the pixels with alpha >= 235 in a 9x9 window, sampled every 2."""
    H, W = au.shape
    out = img.astype(np.float32)
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    colour = np.pad(out, ((4, 4), (4, 4), (0, 0)))
    solid = np.pad(au >= 235, 4)
    for dy in range(-4, 5, 2):
        for dx in range(-4, 5, 2):
            m = solid[4 + dy:4 + dy + H, 4 + dx:4 + dx + W] * np.float32(1 / (1 + (dx * dx + dy * dy) * .08))
            acc += m[..., None] * colour[4 + dy:4 + dy + H, 4 + dx:4 + dx + W]
            wsum += m
    sel = (au > 4) & (au < 246) & (wsum > 0)
    blend = np.clip((1 - au / 255) * .85, 0, .85)
    out[sel] += (acc[sel] / wsum[sel][:, None] - out[sel]) * blend[sel][:, None]
    return out


def load_hook():
    out = pathlib.Path(tempfile.mkdtemp(prefix='decon_hook_', dir=ROOT / 'scratch')) / 'hook.so'
    csrc = ROOT / 'pkg/rmbg_metal/csrc'
    subprocess.run(['cc', '-O2', '-shared', '-fPIC', f'-I{csrc}', str(ROOT / 'bench/decontaminate_hook.c'),
                    '-o', str(out), '-lm', '-ldl', '-lpthread'], check=True)
    lib = ctypes.CDLL(str(out))

    def run(img, au):
        h, w = au.shape
        rgba = np.empty((h, w, 4), np.uint8)
        rc = lib.decontaminate_hook(img.ctypes.data_as(ctypes.c_void_p), au.ctypes.data_as(ctypes.c_void_p), w, h,
                                    rgba.ctypes.data_as(ctypes.c_void_p))
        if rc != 0:
            raise RuntimeError(f'decontaminate_hook failed: {rc}')
        return rgba[..., :3].astype(np.float32)

    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--width', type=int, default=1536)
    ap.add_argument('--height', type=int, default=1152)
    args = ap.parse_args()
    (ROOT / 'scratch').mkdir(exist_ok=True)
    run = load_hook()
    methods = {'none': lambda img, au: img.astype(np.float32), 'previous': previous, 'new': run}
    rows = {'true': [], 'mask': []}
    print(f'{"scene":22s} {"alpha":5s} ' + ' '.join(f'{"colour " + m:>15s}' for m in methods)
          + ' ' + ' '.join(f'{"comp. " + m:>15s}' for m in methods))
    for name in SCENES:
        truth, img, fg = scene(name, args.width, args.height)
        for label, au in (('true', truth), ('mask', mask_alpha(truth))):
            sel = (au >= 5) & (au <= 250) & (truth >= 5)
            colour, comp = [], []
            for f in methods.values():
                e = np.abs(f(img, au) - fg).mean(-1)[sel]
                colour.append(e.mean())
                comp.append((e * au[sel] / 255).mean())
            rows[label].append(colour + comp)
            print(f'{name:22s} {label:5s} ' + ' '.join(f'{v:15.2f}' for v in colour + comp))
    print()
    for label, r in rows.items():
        print(f'{"mean":22s} {label:5s} ' + ' '.join(f'{v:15.2f}' for v in np.mean(r, axis=0)))


if __name__ == '__main__':
    main()
