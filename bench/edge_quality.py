#!/usr/bin/env python3
"""Measure the mask upsampling on its own, with synthetic ground truth.

Builds high-resolution alpha mattes (hair strands, fur, hard edges), composites them over
backgrounds (one close in color to the subject), reduces the alpha to 1024x1024, and upsamples
it again with the real Vulkan kernels (bench/edge_hook.c): bilinear, then --refine-edges.

The network is not involved. "soft N" blurs the 1024 alpha with sigma N to imitate its soft ramps.

Needs numpy and pillow. Run ./tools/shaders.sh first.
"""
import argparse
import ctypes
import pathlib
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

def noise(h, w, rng, cells):
    g = rng.random((cells, cells)).astype(np.float32)
    return np.asarray(Image.fromarray(g).resize((w, h), Image.BICUBIC))

def texture(h, w, rng, base, amp):
    t = sum(noise(h, w, rng, c) * a for c, a in ((6, .5), (40, .3), (300, .2))) - .5
    return np.clip(np.array(base, np.float32) + amp * t[..., None], 0, 255)

def matte(kind, W, H, rng):
    s = 2
    im = Image.new('L', (W * s, H * s), 0)
    d = ImageDraw.Draw(im)
    cx, cy, R = W * s / 2, H * s / 2, H * s * .27
    def strand(x, y, ang, length, width, curl):
        pts = [(x, y)]
        for _ in range(8):
            ang += rng.normal(0, curl)
            x += np.cos(ang) * length / 8
            y += np.sin(ang) * length / 8
            pts.append((x, y))
        d.line(pts, fill=255, width=max(1, int(round(width * s))), joint='curve')
    if kind in ('hair', 'fur'):
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=255)
        n, lo, hi, wl, wh, curl = (900, .15, .6, 1.0, 4.0, .22) if kind == 'hair' else (7000, .03, .14, 1.0, 3.0, .15)
        for _ in range(n):
            t = rng.uniform(0, 2 * np.pi)
            strand(cx + np.cos(t) * R * .95, cy + np.sin(t) * R * .95, t + rng.normal(0, .5),
                   R * rng.uniform(lo, hi), rng.uniform(wl, wh), curl)
    else:
        d.polygon([(cx - R * 1.6, cy + R), (cx - R * .7, cy - R * 1.2), (cx + R * .4, cy - R * .5),
                   (cx + R * 1.7, cy - R * .9), (cx + R * 1.2, cy + R * 1.1)], fill=255)
        d.ellipse([cx - R * .5, cy - R * .2, cx + R * .3, cy + R * .6], fill=0)
        for i in range(8):
            x = cx - R * 1.5 + i * R * .4
            d.line([(x, cy + R), (x + R * .15, cy + R * 1.6)], fill=255, width=int(s * (3 + 3 * i)))
    im = im.resize((W, H), Image.BOX).filter(ImageFilter.GaussianBlur(.6))
    return np.asarray(im, np.float32) / 255

BGS = ('contrast', 'textured', 'clutter', 'near')

def scene(kind, bgkind, W=3072, H=2304, seed=0):
    rng = np.random.default_rng(seed * 101 + len(kind) * 7 + BGS.index(bgkind))
    a = matte(kind, W, H, rng)
    fg_base = np.array([110, 80, 55], np.float32)
    fg = texture(H, W, rng, fg_base, 90)
    if bgkind == 'contrast':
        bg = texture(H, W, rng, [90, 160, 220], 30)
    elif bgkind == 'textured':
        bg = texture(H, W, rng, [130, 140, 90], 140)
    elif bgkind == 'clutter':
        im = Image.new('RGB', (W, H), (150, 150, 150))
        d = ImageDraw.Draw(im)
        for _ in range(250):
            x, y, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(20, 220)
            d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        bg = np.asarray(im.filter(ImageFilter.GaussianBlur(3)), np.float32)
    else:
        bg = texture(H, W, rng, fg_base + [16, 14, 12], 60)
    img = a[..., None] * fg + (1 - a[..., None]) * bg + rng.normal(0, 2, (H, W, 3))
    return a, np.clip(np.rint(img), 0, 255).astype(np.uint8)

def lowres(a, soft, seed=1, n=1024):
    p = Image.fromarray(a.astype(np.float32)).resize((n, n), Image.BOX)
    p = np.asarray(p, np.float32)
    if soft:
        R = 3 if soft < 2 else 6
        k = np.exp(-.5 * (np.arange(-R, R + 1) / float(soft)) ** 2)
        k = (k / k.sum()).astype(np.float32)
        for ax in (0, 1):
            pad = [(R, R) if i == ax else (0, 0) for i in range(2)]
            q = np.pad(p, pad, mode='edge')
            p = sum(k[i] * np.take(q, np.arange(i, i + n), axis=ax) for i in range(2 * R + 1))
    return np.clip(p, 0, 1).astype(np.float32)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_hook():
    out = pathlib.Path(tempfile.mkdtemp(prefix='edge_hook_', dir=ROOT / 'scratch')) / 'hook.so'
    csrc = ROOT / 'pkg/rmbg_metal/csrc'
    subprocess.run(['cc', '-O2', '-shared', '-fPIC', f'-I{csrc}', str(ROOT / 'bench/edge_hook.c'),
                    '-o', str(out), '-lm', '-ldl', '-lpthread'], check=True)
    lib = ctypes.CDLL(str(out))

    def run(img, prob, refine):
        h, w, ch = img.shape
        alpha = np.empty((h, w), np.uint8)
        rc = lib.edge_hook(img.ctypes.data_as(ctypes.c_void_p), w, h, ch,
                           prob.ctypes.data_as(ctypes.c_void_p), prob.shape[0], int(refine),
                           alpha.ctypes.data_as(ctypes.c_void_p))
        if rc != 0:
            raise RuntimeError(f'edge_hook failed: {rc}')
        return alpha.astype(np.float32) / 255

    return run


def edge_band(a, r=6):
    m = ((a > .02) & (a < .98)).astype(np.float64)
    for ax in (0, 1):
        pad = [(r + 1, r) if i == ax else (0, 0) for i in range(2)]
        c = np.cumsum(np.pad(m, pad), axis=ax)
        n = m.shape[ax]
        m = np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, range(n), axis=ax)
    return m > .5


def metrics(q, a, band):
    """Band MAE, band gradient error and whole-image MAE, all in 8-bit levels."""
    gy, gx = np.gradient(q)
    ty, tx = np.gradient(a)
    err = np.abs(q - a)
    return (err[band].mean() * 255, np.hypot(gx - tx, gy - ty)[band].mean() * 255, err.mean() * 255)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--width', type=int, default=4096)
    ap.add_argument('--height', type=int, default=3072)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dump', help='directory for side-by-side crops (truth, bilinear, refined, image)')
    args = ap.parse_args()
    (ROOT / 'scratch').mkdir(exist_ok=True)
    run = load_hook()
    rows = []
    print(f'{"scene":16s} {"input":6s} {"bandMAE bil":>11s} {"ref":>6s} {"grad bil":>9s} {"ref":>6s} {"MAE bil":>8s} {"ref":>6s}')
    for kind in ('hair', 'fur', 'hard'):
        for bg in BGS:
            a, img = scene(kind, bg, args.width, args.height, args.seed)
            band = edge_band(a)
            for soft in (0, 1, 2):
                p = np.ascontiguousarray(lowres(a, soft))
                bil, ref = run(img, p, False), run(img, p, True)
                mb, mr = metrics(bil, a, band), metrics(ref, a, band)
                rows.append((kind, bg, soft, mb, mr))
                print(f'{kind + "/" + bg:16s} soft {soft} {mb[0]:11.2f} {mr[0]:6.2f} {mb[1]:9.2f} {mr[1]:6.2f} {mb[2]:8.3f} {mr[2]:6.3f}')
                if args.dump and soft == 1:
                    d = pathlib.Path(args.dump)
                    d.mkdir(parents=True, exist_ok=True)
                    y, x = args.height // 2 - 160, int(args.width / 2 - args.height * .27) - 260
                    if kind == 'hard':
                        y += int(args.height * .27)
                    crop = lambda v: Image.fromarray(np.rint(v[y:y + 320, x:x + 320] * 255).astype(np.uint8)).convert('RGB')
                    sheet = Image.new('RGB', (1290, 320), (255, 0, 0))
                    for i, tile in enumerate((crop(a), crop(bil), crop(ref), Image.fromarray(img[y:y + 320, x:x + 320]))):
                        sheet.paste(tile, (i * 323, 0))
                    sheet.save(d / f'{kind}_{bg}.png')
    print()
    print(f'{"mean over":16s} {"input":6s} {"bandMAE bil":>11s} {"ref":>6s} {"grad bil":>9s} {"ref":>6s} {"MAE bil":>8s} {"ref":>6s}')
    for label, pick in (('all scenes', lambda r: True), ('near-color bg', lambda r: r[1] == 'near'),
                        ('other bg', lambda r: r[1] != 'near'), ('hair', lambda r: r[0] == 'hair'),
                        ('fur', lambda r: r[0] == 'fur'), ('hard', lambda r: r[0] == 'hard')):
        for soft in (0, 1, 2):
            sel = [r for r in rows if r[2] == soft and pick(r)]
            mb = np.mean([r[3] for r in sel], axis=0)
            mr = np.mean([r[4] for r in sel], axis=0)
            print(f'{label:16s} soft {soft} {mb[0]:11.2f} {mr[0]:6.2f} {mb[1]:9.2f} {mr[1]:6.2f} {mb[2]:8.3f} {mr[2]:6.3f}')
    worse = [f'{r[0]}/{r[1]} soft {r[2]}' for r in rows if r[4][0] > r[3][0] or r[4][1] > r[3][1]]
    print('cases where refine is worse than bilinear on band MAE or gradient:', ', '.join(worse) or 'none')


if __name__ == '__main__':
    main()
