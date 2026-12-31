# Benchmarks

Unless noted, measurements ran on 2026-12-30 on the same test set and model (`isnet-general-use`). Everything outside [v0.2.0](#v020) describes v0.1.0.

![Visual comparison of rembg CPU, brmbg cutouts, studio bokeh plus color decontamination, and 10x amplified alpha error](bench/results/showcase_contact_sheet.png)

## Hardware and toolchain

- Apple M6 Mac: Apple M6 (`arm64`, `T8152`, 12 CPU cores, 12 GPU cores, Metal 4), 32 GiB unified RAM, macOS 27.3.1 (build `26C91`), Apple clang 21.0.0, `blood 0.0.28 (#43475fb3)`, `ffmpeg 9.1`
- Linux x86-64: AMD Ryzen AI 9 HX 370 w/ Radeon 890M (`RADV STRIX1`, Mesa `vulkan-radeon 1:26.3.1-3`, `vulkan-icd-loader 1.4.363.0-1`), 29.0 GiB RAM, Linux `7.3.10-6-omarchy`, GCC `16.2.1`, `glslc 2026.4`, `blood 0.0.28 (#de7e0ab5)`, `ffmpeg n9.1`
- Baseline environment (measured on the Apple M6 Mac): Python 3.12.16 (`uv 0.14.0`), `rembg 2.0.99`, `onnxruntime 1.32.0`, `onnx 1.24.0`, `numpy 2.2.6`, `pillow 13.0.0`
- Model: `ISNet-general-use` (`xuebinqin/DIS`, Apache-2.0). ONNX FP32 weights are `178,648,008` bytes (`md5: fc16ebd8b0c10d971d3513d564d01e29`); exported `.rmbg` v1 FP16 weights are `88,096,768` bytes (`84.02 MiB`).

## Test set

Details and licenses are in [bench/assets/SOURCES.md](bench/assets/SOURCES.md).

- `01_portrait_hair.jpg`: 2967x2278 portrait (CC BY-SA 4.0)
- `02_product.jpg`: 1000x667 car/product photo (MIT, `danielgatis/rembg` examples)
- `03_pet.jpg`: 1440x1079 animal photo (MIT, `danielgatis/rembg` examples)
- `04_busy_street.jpg`: 3927x2823 crowded crosswalk (`Shibuya_crossing.jpg`, CC BY-SA 4.0)
- `05_highres_4k.jpg`: 4160x3120 bird photo (CC BY-SA 4.0)
- `clip_1080p_10s.mp4`: 10.0 s, 1920x1080, 30 fps, 300 frames, spliced from two Wikimedia Commons clips (CC0 and public domain) with a scene cut at frame 150

## Side-by-side summary

Raw JSONL logs are in [bench/results/baseline_rembg.jsonl](bench/results/baseline_rembg.jsonl), [bench/results/rmbg_blood.jsonl](bench/results/rmbg_blood.jsonl) (Apple M6 Metal), and [bench/results/rmbg_blood_linux.jsonl](bench/results/rmbg_blood_linux.jsonl) (Radeon 890M Vulkan).

| Metric | `rembg` CPU (M6) | `rembg` CoreML (M6) | `brmbg` Mac (full) | `brmbg` Mac (`--delta-skip`) | `brmbg` Linux (full) | `brmbg` Linux (`--delta-skip`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Binary / venv size | 358,837,772 B (342.2 MiB) | 358,837,772 B (342.2 MiB) | 820,818 B (801.6 KiB) | 820,818 B (801.6 KiB) | 1,210,864 B (1.15 MiB) | 1,210,864 B (1.15 MiB) |
| Model weights size | 178,648,008 B (170.4 MiB) | 178,648,008 B (170.4 MiB) | 88,096,768 B (84.0 MiB) | 88,096,768 B (84.0 MiB) | 88,096,768 B (84.0 MiB) | 88,096,768 B (84.0 MiB) |
| Cold start (init + warmup) | 1,315.97 ms | 6,632.61 ms | 118.58 ms | 110.26 ms | 374.38 ms | 349.55 ms |
| Single-image median (5 photos) | 701.95 ms | 203.99 ms | 88.48 ms | 86.08 ms | 280.10 ms | 286.01 ms |
| Single-image mean (5 photos) | 696.06 ms | 202.51 ms | 88.81 ms | 88.49 ms | 276.44 ms | 283.51 ms |
| Video FPS (1080p) | 1.479 FPS (15 frames) | 6.050 FPS (15 frames) | 11.895 FPS (300 frames) | 17.212 FPS (300 frames) | 4.746 FPS (300 frames) | 8.244 FPS (300 frames) |
| Peak RSS | 3,146.80 MiB | 2,741.69 MiB | 409.42 MiB | 409.47 MiB | 168.79 MiB | 169.00 MiB |

Notes:
- The Linux binary embeds 25 precompiled Vulkan 1.2 SPIR-V compute shaders (including `VK_VALVE_shader_mixed_float_dot_product` variants for AMD RDNA 3/3.5 with portable FP16 fallback). The macOS binary compiles MSL at runtime via Metal.
- Fresh subprocess CLI invocation (`./brmbg --model ... --in 02_product.jpg --out ...`, spawn through PNG written): `140.51 ms` on Apple M6 Mac; `226.89 ms` on Linux Radeon 890M (`224.03 ms` in the standalone check).
- Single-photo RSS on `02_product.jpg` (1000x667) with `--bg blur:14 --decontaminate --stats`: `29.59 MiB` on Apple M6 (`--bg blur:12`); `60.05 MiB` on Linux Radeon 890M (`gpu=151.54 ms`, `infer_wall=154.90 ms`). Standalone single-photo GPU runs on the Radeon 890M measured `138.41-155.94 ms` across all 5 photos; the `--bench` run measured `201.95-312.47 ms` GPU across the 5 photos after warmup.
- End-to-end 300-frame video export writing a 1.1 GiB lossless alpha-preserving `qtrle` ARGB `.mov` (`--delta-skip`) on Apple M6 ran at `16.73 FPS` (`16.90 FPS` on a second export writing `clip_rgba.mov`, `196` keyframes, `104` skipped, `34.7%` skip ratio). Both Metal and Vulkan produced the exact same `196` keyframes and `104` skipped frames on `clip_1080p_10s.mp4`.
- `rmbg` baseline ran 15 frames for video FPS due to CPU runtime (`10.14 s` for 15 frames); `brmbg` ran all 300 frames.
- Activation arena uses `196,345,856` bytes (`187.25 MiB`) in 13 reusable GPU-private slots on both backends. On Linux, weights are uploaded to GPU memory and the `mmap` view is released, so peak RSS (`168.79 MiB`) reflects host buffers and runtime state. On macOS unified memory, `getrusage(RUSAGE_SELF)` includes the `84.0 MiB` mmap weights, GPU arena, and 4K buffers (`429,309,952 B` full; `429,359,104 B` delta-skip, matching `/usr/bin/time -l` to the byte).

## Conv2D kernel measurements (Apple M6)

On `512x512x128 -> 64` (38.65 GFLOPs, 3x3 stride-1 `d=1`):

| Kernel variant | Best GPU time (ms) | Effective throughput |
| --- | ---: | ---: |
| `conv2d_simdgroup_fp16` (`BM=32, BN=32, BK=16`, FP32 acc) | 7.97 | 4.85 TFLOP/s |
| `conv2d_halo_direct_n64_fp32` (`4x8` halo, `BN=64`, FP32 acc) | 7.87 | 4.91 TFLOP/s |
| `conv_halo_direct_n64_fp16` (`4x8` halo, `BN=64`, FP16 acc) | 7.67 | 5.04 TFLOP/s |

macOS builds use `conv2d_halo_direct_n64_fp32` for `3x3`, stride-1, `d=1`, `c_out % 64 == 0` layers (keeping FP32 accumulation precision) and `conv2d_simdgroup_fp16` for dilated and smaller-channel layers.

Linux Vulkan builds use `conv2d_halo_n64` (`8x8` output tile halo-cached in shared memory, `BN=64`, FP32 acc) and `conv2d_tiled` (`BM=64, BN=64, BK=16`, FP32 acc), automatically selecting `-DMIXED_DOT` (`SPV_VALVE_mixed_float_dot_product`) when the GPU supports `VK_VALVE_shader_mixed_float_dot_product`.

## Per-photo latency and quality

Exporter self-verification (folded FP16 graph interpreted in NumPy vs ONNX Runtime FP32 on `01_portrait_hair.jpg`): `MAE = 0.000006`, `IoU = 0.999998`.

Apple M6 Metal measurements vs `rembg` CPU (`bench/make_showcase.py`, separable Lanczos-3 GPU preprocess):

| Photo | Resolution | `rembg` CPU (ms) | `rembg` CoreML (ms) | Mac GPU (ms) | IoU vs `rembg` | MAE vs `rembg` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `01_portrait_hair.jpg` | 2967x2278 | 745.97 | 291.60 | 87.86 | 0.99975 | 0.00178 |
| `02_product.jpg` | 1000x667 | 664.17 | 145.54 | 78.53 | 0.99959 | 0.00121 |
| `03_pet.jpg` | 1440x1079 | 654.87 | 153.10 | 79.39 | 0.99946 | 0.00142 |
| `04_busy_street.jpg` | 3927x2823 | 701.95 | 203.99 | 81.23 | 0.97210 | 0.00216 |
| `05_highres_4k.jpg` | 4160x3120 | 713.36 | 218.33 | 90.19 | 0.95657 | 0.00017 |

Cross-backend parity (Linux Radeon 890M Vulkan vs Apple M6 Metal raw 8-bit alpha masks):

| Photo | Resolution | Linux standalone GPU (ms) | Linux `--bench` GPU (ms) | IoU vs Metal | MAE vs Metal | Max pixel diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `01_portrait_hair.jpg` | 2967x2278 | 146.21 | 266.15 | 0.999996 | 0.000002 | 1 / 255 |
| `02_product.jpg` | 1000x667 | 151.54 | 227.59 | 0.999983 | 0.000003 | 1 / 255 |
| `03_pet.jpg` | 1440x1079 | 144.92 | 206.39 | 0.999991 | 0.000005 | 1 / 255 |
| `04_busy_street.jpg` | 3927x2823 | 149.55 | 298.80 | 0.999208 | 0.000043 | 1 / 255 |
| `05_highres_4k.jpg` | 4160x3120 | 155.94 | 286.31 | 0.999771 | 0.000001 | 1 / 255 |

Switching `preprocess` from bilinear/box downscale to separable GPU Lanczos-3 raised `04_busy_street.jpg` IoU from `0.69419` to `0.97210` (and cut MAE from `0.01737` to `0.00216`), while bringing photos 1 through 3 above `0.9994` IoU vs `rembg`. On `05_highres_4k.jpg`, the bird covers 0.35% of the frame, so `MAE = 0.00017`.

## Video temporal delta skipping (300 frames, 1080p)

Comparing v1 (8x8 block diff + bilateral refine) vs v2 (4x4 sub-block peak diff + +/-4 px local SAD block-match warp + bilateral refine) against `brmbg` `full` per-frame masks on Apple M6:

| Metric | Delta-skip v1 (Mac) | Delta-skip v2 (Mac) |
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

## v0.2.0

### Release build

Measured on 2026-12-31 with the published binaries, one `--bench` run per mode, no video encoding. Raw logs: [Linux](bench/results/rmbg_blood_linux_v0.2.0.jsonl), [Mac](bench/results/rmbg_blood_mac_v0.2.0.jsonl).

| Metric | Radeon 890M (full) | Radeon 890M (`--delta-skip`) | Apple M6 (full) | Apple M6 (`--delta-skip`) |
| --- | ---: | ---: | ---: | ---: |
| Binary size | 1,808,880 B | 1,808,880 B | 1,252,450 B | 1,252,450 B |
| Cold start (init + warmup) | 196.94 ms | 175.06 ms | 127.41 ms | 106.74 ms |
| Single-image median (5 photos) | 146.45 ms | 151.22 ms | 85.80 ms | 84.69 ms |
| Single-image mean (5 photos) | 147.64 ms | 151.43 ms | 89.91 ms | 90.01 ms |
| 300-frame 1080p clip | 7.26 FPS | 11.68 FPS | 12.63 FPS | 21.00 FPS |
| Keyframes / skipped | 300 / 0 | 163 / 137 | 300 / 0 | 163 / 137 |
| Peak RSS | 169.38 MiB | 168.91 MiB | 478.08 MiB | 478.25 MiB |

### Development builds

The rest of this section was measured on 2026-12-30, before the final code was merged, one run per figure, on the Radeon 890M unless a row says otherwise. Raw Linux log: [bench/results/rmbg_blood_linux_v2.jsonl](bench/results/rmbg_blood_linux_v2.jsonl).

v0.1.0 was rerun the same evening for the speed comparison. Both versions were faster than in the tables above; the cause was not investigated.

| 300-frame 1080p clip, no encode | v0.1.0 | v0.2.0 |
| --- | ---: | ---: |
| Full | 6.88 FPS | 6.82 FPS |
| `--delta-skip` | 9.96 FPS | 10.79 FPS |
| Keyframes / skipped | 196 / 104 | 163 / 137 |

Cold start was 175-192 ms and the single-photo median 144-150 ms. Peak RSS for the full bench run was 170 MiB. PNG cutouts of the five photos are byte-identical to v0.1.0 when no v0.2.0 options are used.

### Apple M6

Same clip, decoded and encoded to H.264 MP4 on a solid background, so these are not comparable with the no-encode table above.

| 300-frame 1080p clip, H.264 output | v0.1.0 | v0.2.0 |
| --- | ---: | ---: |
| Full | 11.65 FPS | 11.21 FPS |
| `--delta-skip` | 16.90 FPS | 17.54 FPS |
| Keyframes / skipped | 196 / 104 | 163 / 137 |

PNG cutouts of the five photos are byte-identical to v0.1.0 on the same Mac when no v0.2.0 options are used.

Largest difference between Linux and Mac masks, in 8-bit levels:

| Mode | Input | Max difference |
| --- | --- | ---: |
| Default | 5 photos | 1 |
| `--refine-edges` | 5 photos | 10 |
| Full, `--delta-skip` | first 60 video frames | 1 |
| `--smooth` | first 60 video frames | 16 |
| `--delta-skip --smooth --refine-edges --feather 2` | first 60 video frames | 2 |

At most 0.0001% of the pixels in any mask differ by more than 8 levels. `--smooth` rounds motion to whole pixels, so a vector that lands exactly between two pixels can go either way on a different compiler.

`bench/check_video.sh` passes on the Mac. `bench/check_images.sh` needs ImageMagick, which that Mac does not have, so it ran on Linux with each `brmbg` call sent to the Mac; the six model-lookup cases were run there by hand.

### Delta-skip quality

IoU of each `--delta-skip` mask against the same version's full-inference mask, from `bench/temporal_quality.py`. The thresholds were tuned on the bench clip and on synthetic clips made from the bench photos. The other two clips were not used for tuning: 120 frames each at 1280x720, from 20 s into [Geese at Horse Pond](https://commons.wikimedia.org/wiki/File:Geese_at_Horse_Pond,_Park_Road,_Little_Easton,_Essex,_England_02.webm) and 1 s into [Man Interacts With Ted Jonsson Sculpture](https://commons.wikimedia.org/wiki/File:Man_Interacts_With_Ted_Jonsson_Sculpture_On_Lea_Hill_Campus.ogv).

| Clip | Version | Mean IoU | 5th percentile | Min | Keyframes / skipped |
| --- | --- | ---: | ---: | ---: | ---: |
| Bench clip | v0.1.0 (from the table above) | 0.959 | 0.770 | 0.111 | 196 / 104 |
| Bench clip | v0.2.0 | 0.983 | 0.941 | 0.640 | 163 / 137 |
| Geese | v0.1.0 | 0.906 | 0.256 | 0.216 | 10 / 110 |
| Geese | v0.2.0 | 0.992 | 0.980 | 0.972 | 56 / 64 |
| Sculpture (dark) | v0.1.0 | 0.885 | 0.490 | 0.022 | 54 / 66 |
| Sculpture (dark) | v0.2.0 | 0.977 | 0.795 | 0.564 | 100 / 20 |

v0.2.0 is more accurate on all three and slower than v0.1.0 on the last two, because it uses more keyframes there. On the dark clip it is only slightly faster than full mode. On the bench clip, the frames that still score low are ones where the full-inference mask itself changes sharply between neighboring frames.

`--smooth` cut mask flicker on the bench clip from 14.4% to 3.0% of still edge pixels jumping by more than 32 levels between frames (full mode, measured before the v2 branches were merged).

### Video formats

The 10 s 1080p bench clip with a transparent background:

| Codec | Bytes | Encoder speed alone |
| --- | ---: | ---: |
| `qtrle` | 1,337,219,819 | 50 FPS |
| ProRes 4444 | 451,719,438 | 35 FPS |
| VP9 with alpha | 6,625,378 | 49 FPS |

### Edge refinement

`bench/edge_quality.py` runs the GPU kernels on synthetic mattes with known alpha (12 scenes, 4096x3072). Values are mean absolute error in the edge band, in 8-bit levels.

| Blur added to the 1024x1024 mask | Default | `--refine-edges` |
| --- | ---: | ---: |
| None | 27.05 | 12.83 |
| Sigma 1 | 47.61 | 26.47 |
| Sigma 2 | 62.47 | 44.39 |

Real photos gain less. Window frames in `04_busy_street.jpg` and earrings in `01_portrait_hair.jpg` get sharper, the hairline in `01_portrait_hair.jpg` does not visibly change, and the bird and post in `05_highres_4k.jpg` get a jagged fringe. The added GPU time was 0.7-4.2 ms per photo, within run-to-run noise, plus 40 MiB of GPU memory.

### Decontamination

`bench/decontaminate_quality.py` runs the GPU kernels on 12 synthetic scenes with a known foreground color. Values are the mean absolute color error at soft pixels, in 8-bit levels. The kernel's constants were tuned on these scenes and the bench photos.

| Alpha given to the kernel | No decontamination | v0.1.0 | v0.2.0 |
| --- | ---: | ---: | ---: |
| True alpha | 54.6 | 36.6 | 5.7 |
| Reduced to 1024x1024 and blurred, like the model's mask | 48.4 | 44.6 | 9.4 |

On the bench photos, a stray hair in `01_portrait_hair.jpg` loses the orange of the wall behind it, and the green fringe on the mane in `03_pet.jpg` shrinks but does not go away, because the mask keeps some of that grass as solid. Two spots get worse: the lit side of the post in `05_highres_4k.jpg` turns darker, and a faint poster in the half-transparent building in `04_busy_street.jpg` is washed out. In a clip with fast motion, still pixels vary more between frames (mean 1.28 levels against 0.69). It adds about 0.65 ms per 1080p frame and 2.7 ms at 4K on the Radeon 890M.

### Zoom

Cutouts of the portrait, car and lion pasted onto four backgrounds, 12 images per size. Boundary error is the mean absolute alpha error within 8 px of the true edge. The true masks came from this same model at full size, which favors it.

| Subject box, share of frame | Without `--zoom` | With `--zoom` | Second pass used |
| --- | ---: | ---: | ---: |
| 2% | 29.2% | 27.6% | 3 of 12 |
| 5% | 23.3% | 19.9% | 8 of 12 |
| 10% | 20.0% | 16.1% | 10 of 12 |
| 25% | 18.4% | 18.4% | 0 of 12 |

The lion at 10% got worse on some backgrounds. On `05_highres_4k.jpg` zoom removes the post and keeps the bird; GPU time went from 183 to 288 ms on the Radeon 890M and from 88 to 168 ms on the M6.

### Output size

With `--bg '#ffffff'`, in bytes:

| Photo | PNG | WebP | JPEG (quality 92) |
| --- | ---: | ---: | ---: |
| `01_portrait_hair.jpg` | 4,425,292 | 3,415,178 | 1,037,526 |
| `02_product.jpg` | 215,747 | 171,052 | 66,705 |
| `03_pet.jpg` | 1,146,187 | 833,604 | 284,070 |
| `04_busy_street.jpg` | 2,539,740 | 2,266,612 | 736,912 |
| `05_highres_4k.jpg` | 175,661 | 113,224 | 372,259 |

## Checks and zero-network proof

1. `blood check`: `ok: check` (macOS and Linux).
2. `blood lint`: `ok: 0 lint findings` (macOS and Linux).
3. `blood test`: `76/76` passed on macOS Metal and on Linux Radeon 890M Vulkan.
4. `package.blood` capabilities omit `.Net` across all four packages:
   - `pkg/rmbg_core/package.blood`: `caps: []`, `test_caps: []`, `Dep { name: "image", source: .Blood, caps: [] }`
   - `pkg/rmbg_metal/package.blood`: `caps: []`, `test_caps: []`, `ffi: Ffi { symbols: ["rmbg_metal_*"], ... }`
   - `pkg/rmbg_matting/package.blood`: `caps: []`, `test_caps: []`
   - `pkg/rmbg_cli/package.blood`: `caps: [.Fs, .Stdio, .Env, .Process, .Clock]`, `Dep { name: "rmbg.metal", caps: [], allow_ffi: true }`
5. macOS `otool -L ./brmbg` links only `Metal.framework`, `Foundation.framework`, `libSystem.B.dylib`, `CoreFoundation.framework`, and `libobjc.A.dylib`.
6. Linux `ldd ./brmbg` links only `linux-vdso.so.1`, `libc.so.6`, and `/lib64/ld-linux-x86-64.so.2`. (`libvulkan.so.1` is loaded at runtime with `dlopen`.)
7. `nm -u ./brmbg` (macOS) and `nm -D ./brmbg` (Linux) matched zero symbols for `socket|connect|getaddrinfo|sendto|recvfrom|curl|ssl|http|tls|CFNetwork|Network\.framework`.
8. `sandbox-exec -p "(version 1)(allow default)(deny network*)" ./brmbg --model weights/isnet-general-use.fp16.rmbg --in bench/assets/02_product.jpg --out /tmp/sb_final.png --bg "blur:14" --decontaminate` exited `0` (`gpu=79.24ms`, `wall=89.29ms`).
9. `MTL_SHADER_VALIDATION=1` on macOS produced bit-identical outputs on `02_product.jpg` (`--bg blur:14 --decontaminate`: RGB mean `105.46`; `--decontaminate`: RGB mean `105.36`, alpha mean `69.19`).
