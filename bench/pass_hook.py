"""Builds bench/pass_hook.c against the engine for this system and calls it from numpy."""
import ctypes
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def load():
    csrc = ROOT / 'pkg/rmbg_metal/csrc'
    (ROOT / 'scratch').mkdir(exist_ok=True)
    out = pathlib.Path(tempfile.mkdtemp(prefix='pass_hook_', dir=ROOT / 'scratch')) / 'hook.so'
    if sys.platform == 'darwin':
        adapter = ['-fobjc-arc', str(csrc / 'metal_engine.m'), '-framework', 'Metal', '-framework', 'Foundation']
    else:
        adapter = [str(csrc / 'vulkan_engine.c'), '-ldl', '-lpthread']
    subprocess.run(['cc', '-O2', '-shared', '-fPIC', f'-I{csrc}', str(ROOT / 'bench/pass_hook.c'),
                    str(csrc / 'engine_core.c'), *adapter, '-o', str(out)], check=True)
    return ctypes.CDLL(str(out))


def upsample(lib, img, prob, refine):
    """The alpha the engine makes of a square probability map, 0..1."""
    h, w, ch = img.shape
    alpha = np.empty((h, w), np.uint8)
    rc = lib.upsample_hook(_ptr(img), w, h, ch, _ptr(prob), prob.shape[0], int(refine), _ptr(alpha))
    if rc != 0:
        raise RuntimeError(f'upsample_hook failed: {rc}')
    return alpha.astype(np.float32) / 255


def decontaminate(lib, img, alpha):
    """The foreground colour the engine estimates for an RGB image and its alpha, 0..255."""
    h, w = alpha.shape
    rgba = np.empty((h, w, 4), np.uint8)
    rc = lib.decontaminate_hook(_ptr(img), _ptr(alpha), w, h, _ptr(rgba))
    if rc != 0:
        raise RuntimeError(f'decontaminate_hook failed: {rc}')
    return rgba[..., :3].astype(np.float32)
