# Benchmarks

All measurements ran on 2026-12-30 on the same machine (`macm6`) and test set.

![Visual comparison of rembg CPU, rmbg.blood cutouts, studio bokeh plus color decontamination, and 10x amplified alpha error](bench/results/showcase_contact_sheet.png)

## Hardware and toolchain

- CPU / GPU: Apple M6 (`arm64`, `T8152`, 12 CPU cores, 12 GPU cores, Metal 4 support)
- Memory: 34,359,738,368 bytes (32 GiB unified RAM)
- OS: macOS 27.3.1 (build `26C91`), Darwin 27.3.0
- C compiler: Apple clang 21.0.0 (`clang-2100.5.3.3`)
- Developer tools: `/Library/Developer/CommandLineTools` (no `Xcode.app`; MSL shaders compile at runtime via `[MTLDevice newLibraryWithSource:options:error:]`)
- Blood compiler: `blood 0.0.28 (#43475fb3, store vintage #b6a0044a)` (tag `v0.0.28`, commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`)
- Video tool: `ffmpeg 9.1` (Homebrew)
- Baseline environment: Python 3.12.16 (`uv 0.14.0`), `rembg 2.0.99`, `onnxruntime 1.32.0`, `onnx 1.24.0`, `numpy 2.2.6`, `pillow 13.0.0`
- Model: `ISNet-general-use` (`xuebinqin/DIS`, Apache-2.0). ONNX FP32 weights are 178,648,008 bytes (`md5: fc16ebd8b0c10d971d3513d564d01e29`); exported `.rmbg` v1 FP16 weights are 88,096,768 bytes (84.02 MiB).

## Test set

Details and licenses are in `bench/assets/SOURCES.md`.

- `01_portrait_hair.jpg`: 2967x2278 portrait (CC BY-SA 4.0)
- `02_product.jpg`: 1000x667 car/product photo (MIT, `danielgatis/rembg` examples)
- `03_pet.jpg`: 1440x1079 animal photo (MIT, `danielgatis/rembg` examples)
- `04_busy_street.jpg`: 3927x2823 crowded crosswalk (`Shibuya_crossing.jpg`, CC BY-SA 4.0)
- `05_highres_4k.jpg`: 4160x3120 bird photo (CC BY-SA 4.0)
- `clip_1080p_10s.mp4`: 10.0 s, 1920x1080, 30 fps, 300 frames, spliced from two Wikimedia Commons clips (CC0 and public domain) with a scene cut at frame 150

## Side-by-side summary

Raw JSONL logs are in `bench/results/baseline_rembg.jsonl` and `bench/results/rmbg_blood.jsonl`.

| Metric | `rembg` (CPU) | `rembg` (CoreML) | `rmbg.blood` (full) | `rmbg.blood` (`--delta-skip`) |
| --- | ---: | ---: | ---: | ---: |
| Binary / venv size | 358,837,772 B (342.2 MiB) | 358,837,772 B (342.2 MiB) | 820,823 B (801.6 KiB) | 820,823 B (801.6 KiB) |
| Model weights size | 178,648,008 B (170.4 MiB) | 178,648,008 B (170.4 MiB) | 88,096,768 B (84.0 MiB) | 88,096,768 B (84.0 MiB) |
| Cold start (init + warmup) | 1,315.97 ms | 6,632.61 ms | 118.58 ms | 110.26 ms |
| Single-image median (5 photos) | 701.95 ms | 203.99 ms | 88.48 ms | 86.08 ms |
| Single-image mean (5 photos) | 696.06 ms | 202.51 ms | 88.81 ms | 88.49 ms |
| Video FPS (1080p) | 1.479 FPS (15 frames) | 6.050 FPS (15 frames) | 11.895 FPS (300 frames) | 17.212 FPS (300 frames) |
| Peak RSS (`/usr/bin/time -l`) | 3,146.80 MiB | 2,741.69 MiB | 409.42 MiB | 409.47 MiB |

Notes:
- Fresh subprocess CLI invocation (`./rmbg.blood --model ... --in 02_product.jpg --out /tmp/cold_cut.png`, process spawn through PNG written to disk) took 140.51 ms.
- Single-photo RSS on `02_product.jpg` (1000x667) with `--bg blur:12 --decontaminate --stats` was 29.59 MiB (`open=189.70ms`, `decode=3.74ms`, `gpu=86.92ms`, `infer_wall=97.15ms`, `encode=33.02ms`).
- End-to-end 300-frame video export writing a 1.1 GiB lossless alpha-preserving `qtrle` ARGB `.mov` (`--delta-skip`) ran at 16.73 FPS (196 keyframes, 104 skipped frames, 34.7% skip ratio).
- Full per-frame mode recorded `keyframes=300, skipped=0` via `TemporalScheduler.record_full_frame()`.
- `rmbg` baseline ran 15 frames for video FPS due to CPU runtime (10.14 s for 15 frames); `rmbg.blood` ran all 300 frames.
- `rmbg.blood` activation arena uses 196,345,856 bytes (187.25 MiB) in 13 reusable `MTLResourceStorageModePrivate` slots. Peak RSS during the full 5-photo plus 300-frame video run includes the 84.0 MiB mmap weights, the activation arena, and 4K image buffers. `getrusage(RUSAGE_SELF)` inside `--bench` matched `/usr/bin/time -l` to the byte (`429,309,952` B full; `429,359,104` B delta-skip).

## Conv2D kernel measurements (Apple M6)

On `512x512x128 -> 64` (38.65 GFLOPs, 3x3 stride-1 `d=1`):

| Kernel variant | Best GPU time (ms) | Effective throughput |
| --- | ---: | ---: |
| `conv2d_simdgroup_fp16` (`BM=32, BN=32, BK=16`, FP32 acc) | 7.97 | 4.85 TFLOP/s |
| `conv2d_halo_direct_n64_fp32` (`4x8` halo, `BN=64`, FP32 acc) | 7.87 | 4.91 TFLOP/s |
| `conv_halo_direct_n64_fp16` (`4x8` halo, `BN=64`, FP16 acc) | 7.67 | 5.04 TFLOP/s |

Production builds use `conv2d_halo_direct_n64_fp32` for `3x3`, stride-1, `d=1`, `c_out % 64 == 0` layers (keeping FP32 accumulation precision) and `conv2d_simdgroup_fp16` for dilated and smaller-channel layers.

## Per-photo latency and quality (`rmbg.blood` v2 vs `rembg`)

Exporter self-verification (folded FP16 graph interpreted in NumPy vs ONNX Runtime FP32 on `01_portrait_hair.jpg`): `MAE = 0.000006`, `IoU = 0.999998`.

Measurements below are from `bench/make_showcase.py` (batch run with separable Lanczos-3 GPU preprocess) and `bench/results/baseline_rembg.jsonl`:

| Photo | Resolution | `rembg` CPU (ms) | `rembg` CoreML (ms) | `rmbg.blood` GPU (ms) | IoU vs `rembg` | MAE vs `rembg` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `01_portrait_hair.jpg` | 2967x2278 | 745.97 | 291.60 | 87.86 | 0.99975 | 0.00178 |
| `02_product.jpg` | 1000x667 | 664.17 | 145.54 | 78.53 | 0.99959 | 0.00121 |
| `03_pet.jpg` | 1440x1079 | 654.87 | 153.10 | 79.39 | 0.99946 | 0.00142 |
| `04_busy_street.jpg` | 3927x2823 | 701.95 | 203.99 | 81.23 | 0.97210 | 0.00216 |
| `05_highres_4k.jpg` | 4160x3120 | 713.36 | 218.33 | 90.19 | 0.95657 | 0.00017 |

Switching `preprocess` from bilinear/box downscale to separable GPU Lanczos-3 raised `04_busy_street.jpg` IoU from `0.69419` to `0.97210` (and cut MAE from `0.01737` to `0.00216`), while bringing photos 1 through 3 above `0.9994` IoU. On `05_highres_4k.jpg`, the bird covers 0.35% of the frame, so `MAE = 0.00017`.

## Video temporal delta skipping (300 frames, 1080p)

Comparing v1 (8x8 block diff + bilateral refine) vs v2 (4x4 sub-block peak diff + +/-4 px local SAD block-match warp + bilateral refine) against `rmbg.blood` `full` per-frame masks:

| Metric | Delta-skip v1 | Delta-skip v2 |
| --- | ---: | ---: |
| Video FPS (no disk encode) | 24.136 FPS | 17.212 FPS |
| Keyframes / skipped | 138 / 162 (54.0%) | 196 / 104 (34.7%) |
| Mean IoU vs `full` | 0.92200 | 0.95907 |
| Median IoU vs `full` | 0.98548 | 1.00000 |
| 5th percentile IoU vs `full` | 0.59021 | 0.76972 |
| Min IoU vs `full` | 0.00705 (frame 46) | 0.11146 (frame 41) |
| Mean MAE vs `full` | 0.01807 | 0.00799 |
| Scene cut at frame 150 | Keyframe (`IoU = 1.00000`) | Keyframe (`IoU = 1.00000`) |

v2 keeps the default quality-oriented thresholds (`--motion-thresh 0.045 --edge-thresh 0.065 --cut-thresh 0.15 --keyframe-interval 15`). Raise `--cut-thresh` for a higher skip ratio when speed matters more than worst-case fast-motion IoU.

## Checks and zero-network proof

1. `blood check`: `ok: check`.
2. `blood lint`: `ok: 0 lint findings` (0 errors, 0 warnings, 0 advice across all three packages).
3. `blood test`: `31/31` passed (24 core, 3 Metal GPU, 4 CLI).
4. `package.blood` capabilities omit `.Net` across all three packages:
   - `pkg/rmbg_core/package.blood`: `caps: []`, `test_caps: []`, `Dep { name: "image", source: .Blood, caps: [] }`
   - `pkg/rmbg_metal/package.blood`: `caps: []`, `test_caps: []`, `ffi: Ffi { symbols: ["rmbg_metal_*"], ... }`
   - `pkg/rmbg_cli/package.blood`: `caps: [.Fs, .Stdio, .Env, .Process, .Clock]`, `Dep { name: "rmbg.metal", caps: [], allow_ffi: true }`
5. `otool -L ./rmbg.blood` outputs only:
   - `/System/Library/Frameworks/Metal.framework/Versions/A/Metal`
   - `/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation`
   - `/usr/lib/libSystem.B.dylib`
   - `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation`
   - `/usr/lib/libobjc.A.dylib`
6. `nm -u ./rmbg.blood | grep -iE "socket|connect|getaddrinfo|sendto|recvfrom|curl|ssl|http|tls|CFNetwork|Network\.framework"` returned zero matches.
7. `sandbox-exec -p "(version 1)(allow default)(deny network*)" ./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in bench/assets/02_product.jpg --out /tmp/sb_final.png --bg "blur:14" --decontaminate` exited `0` (`gpu=79.24ms`, `wall=89.29ms`).
8. `MTL_SHADER_VALIDATION=1` produced bit-identical outputs on `02_product.jpg` (`--bg blur:14 --decontaminate`: RGB mean `105.46`; `--decontaminate`: RGB mean `105.36`, alpha mean `69.19`).
