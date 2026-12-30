# Benchmarks

All measurements ran on 2026-12-30 on the same machine (`macm6`) and test set.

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
| Binary / venv size | 358,837,772 B (342.2 MiB) | 358,837,772 B (342.2 MiB) | 804,295 B (785.4 KiB) | 804,295 B (785.4 KiB) |
| Model weights size | 178,648,008 B (170.4 MiB) | 178,648,008 B (170.4 MiB) | 88,096,768 B (84.0 MiB) | 88,096,768 B (84.0 MiB) |
| Cold start (init + warmup) | 1,315.97 ms | 6,632.61 ms | 127.02 ms | 110.56 ms |
| Single-image median (5 photos) | 701.95 ms | 203.99 ms | 88.06 ms | 86.40 ms |
| Single-image mean (5 photos) | 696.06 ms | 202.51 ms | 92.59 ms | 92.63 ms |
| Video FPS (1080p) | 1.479 FPS (15 frames) | 6.050 FPS (15 frames) | 11.550 FPS (300 frames) | 24.136 FPS (300 frames) |
| Peak RSS (`/usr/bin/time -l`) | 3,146.80 MiB | 2,741.69 MiB | 409.02 MiB | 409.09 MiB |

Notes:
- Fresh subprocess CLI invocation (`./rmbg.blood --model ... --in 02_product.jpg --out /tmp/cold_cut.png`, process spawn through PNG written to disk) took 149.52 ms.
- End-to-end 300-frame video export writing a 1.1 GiB lossless alpha-preserving `qtrle` ARGB `.mov` (`--delta-skip`) ran at 22.69 FPS (138 keyframes, 162 skipped frames, 54.0% skip ratio).
- In the `full` summary JSONL row, `keyframes` reports `0` because `TemporalScheduler.mark_keyframe()` updates `last_keyframe_idx` without incrementing the delta-skip counter when `--delta-skip` is off; all 300 frames ran full inference.
- `rmbg` baseline ran 15 frames for video FPS due to CPU runtime (10.14 s for 15 frames); `rmbg.blood` ran all 300 frames.
- `rmbg.blood` activation arena uses 196,345,856 bytes (187.25 MiB) in 13 reusable `MTLResourceStorageModePrivate` slots. Peak RSS includes the 84.0 MiB mmap weights, the activation arena, and 4K image buffers. `getrusage(RUSAGE_SELF)` inside `--bench` matched `/usr/bin/time -l` (428,851,200 B vs 428,883,968 B in full mode; both 428,965,888 B in delta-skip mode).

## Per-photo latency (`rmbg.blood`)

From the `full` and `delta-skip` runs in `bench/results/rmbg_blood.jsonl` (post-warmup):

| Photo | Resolution | `rembg` CPU (ms) | `rembg` CoreML (ms) | `rmbg.blood` GPU (ms) | `rmbg.blood` wall (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| `01_portrait_hair.jpg` | 2967x2278 | 745.97 | 291.60 | 81.27 | 88.06 |
| `02_product.jpg` | 1000x667 | 664.17 | 145.54 | 80.99 | 81.62 |
| `03_pet.jpg` | 1440x1079 | 654.87 | 153.10 | 81.46 | 82.84 |
| `04_busy_street.jpg` | 3927x2823 | 701.95 | 203.99 | 82.00 | 91.32 |
| `05_highres_4k.jpg` | 4160x3120 | 713.36 | 218.33 | 91.70 | 119.13 |

Per-op GPU profiling (1920x1080 input, 243 ops total):

| Op type | Count | Total GPU time (ms) |
| --- | ---: | ---: |
| `CONV2D` (`simdgroup_matrix` + stem/head) | 114 | 73.36 |
| `CONCAT` | 50 | 3.04 |
| `ADD` | 11 | 2.22 |
| `MAXPOOL2D` | 33 | 0.77 |
| `UPSAMPLE_BILINEAR` | 34 | 0.69 |
| Total (pre-sigmoid) | 242 | 80.07 |

## Matte quality

Exporter self-verification (folded FP16 graph interpreted in NumPy vs ONNX Runtime FP32 on `01_portrait_hair.jpg`): `MAE = 0.000006`, `IoU = 0.999998`.

Photo alpha masks (`rmbg.blood` vs `rembg` CPU reference masks, threshold `>= 128` for IoU, MAE normalized to `[0, 1]`):

| Photo | Resolution | IoU | MAE |
| --- | --- | ---: | ---: |
| `01_portrait_hair.jpg` | 2967x2278 | 0.99902 | 0.00205 |
| `02_product.jpg` | 1000x667 | 0.99827 | 0.00161 |
| `03_pet.jpg` | 1440x1079 | 0.99773 | 0.00211 |
| `04_busy_street.jpg` | 3927x2823 | 0.69419 | 0.01737 |
| `05_highres_4k.jpg` | 4160x3120 | 0.96094 | 0.00023 |

On `04_busy_street.jpg` (6.62% foreground across thousands of small pedestrians downscaled 3.8x to 1024x1024), even ONNX Runtime FP32 with Pillow bilinear resize vs ONNX Runtime FP32 with Pillow LANCZOS resize scored `IoU = 0.63872`. Antialiased GPU box averaging in `preprocess_rgb_to_nhwc_fp16` scored `0.69419` against `rembg` LANCZOS (up from `0.67728` with un-antialiased bilinear). On `05_highres_4k.jpg` (0.35% foreground), antialiased GPU box averaging moved IoU from `0.95543` to `0.96094` (`MAE = 0.00023`).

Video alpha masks vs `rembg` CPU reference (sampled frames):

| Frame | Mode | IoU | MAE |
| --- | --- | ---: | ---: |
| `frame_000.png` | `full` | 0.99613 | 0.00187 |
| `frame_000.png` | `delta-skip` (keyframe) | 0.99613 | 0.00187 |
| `frame_010.png` | `full` | 0.99610 | 0.00157 |
| `frame_010.png` | `delta-skip` (skipped) | 0.89842 | 0.02202 |

All 300 video frames, `--delta-skip` vs `rmbg.blood` `full` per-frame reference:
- Keyframes: 138; skipped: 162 (54.0% skip ratio)
- Scene cut at frame 150: detected as keyframe (`IoU[150] = 1.00000`)
- Median IoU: `0.98548`
- Mean IoU: `0.92200`
- 5th percentile IoU: `0.59021`
- Min IoU: `0.00705` (at frame 46, `ref_fg = 32.69%`, where ISNet changed subject selection during rapid motion before the next keyframe)
- Mean MAE: `0.01807`
- Average GPU time per skipped frame: `0.353 ms` (diff) + `0.245 ms` (bilateral edge refinement)

## Zero-network verification

1. Package capabilities in `package.blood` omit `.Net` across all three packages:
   - `pkg/rmbg_core/package.blood`: `caps: []`, `test_caps: []`, `Dep { name: "image", source: .Blood, caps: [] }`
   - `pkg/rmbg_metal/package.blood`: `caps: []`, `test_caps: []`, `ffi: Ffi { symbols: ["rmbg_metal_*"], ... }`
   - `pkg/rmbg_cli/package.blood`: `caps: [.Fs, .Stdio, .Env, .Process, .Clock]`, `Dep { name: "rmbg.metal", caps: [], allow_ffi: true }`
2. `blood map --sig` shows zero network service dependencies; `rmbg.core` functions have no `needs` clause and `rmbg.metal` functions declare only `needs { MetalShim }`.
3. `otool -L ./rmbg.blood` outputs only:
   - `/System/Library/Frameworks/Metal.framework/Versions/A/Metal`
   - `/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation`
   - `/usr/lib/libSystem.B.dylib`
   - `/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation`
   - `/usr/lib/libobjc.A.dylib`
4. `nm -u ./rmbg.blood | grep -iE "socket|connect|getaddrinfo|sendto|recvfrom|curl|ssl|http|tls|CFNetwork|Network\.framework"` returned zero matches.
5. Running under macOS kernel network denial (`sandbox-exec -p "(version 1)(allow default)(deny network*)" ./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in bench/assets/02_product.jpg --out /tmp/sandbox_cut.png`) exited `0` (`gpu=80.32ms wall=89.47ms`) and wrote a valid 989 KiB RGBA PNG.
