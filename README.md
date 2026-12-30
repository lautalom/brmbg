# brmbg

Local image and video background removal for Mac and Linux, written in Blood (`v0.0.28`) with Apple Metal and Vulkan 1.2 FP16 compute kernels. It uses no Python runtime, OpenCV, Docker image, or network access.

![Visual comparison of rembg CPU, brmbg cutouts, studio bokeh plus color decontamination, and 10x amplified alpha error](bench/results/showcase_contact_sheet.png)

| Metric (same 5 photos up to 4K + 300-frame 1080p clip) | `brmbg` Linux (Radeon 890M, Vulkan) | `brmbg` Mac (Apple M6, Metal) | `rembg` CoreML (M6) | `rembg` CPU (M6) |
| --- | ---: | ---: | ---: | ---: |
| Binary / venv size (excluding weights) | **1.15 MB** (`1,210,864 B`) | **0.78 MB** (`820,818 B`) | 342.2 MiB | 342.2 MiB |
| Weights (`isnet-general-use`) | **84.0 MiB** FP16 | **84.0 MiB** FP16 | 170.4 MiB FP32 | 170.4 MiB FP32 |
| Cold start (init + warmup) | **350 ms** | **110 ms** | 6,633 ms | 1,316 ms |
| Single-image median (5 photos) | **286 ms** (`138-156 ms` standalone) | **86 ms** | 204 ms | 702 ms |
| Video FPS (1080p, `--delta-skip`) | **8.24 FPS** (`4.75` full) | **17.21 FPS** (`11.90` full) | 6.05 FPS | 1.48 FPS |
| Peak RSS (full bench run) | **169 MiB** | **409 MiB** | 2,742 MiB | 3,147 MiB |

Linux Vulkan and macOS Metal match within 1/255 max pixel difference across all 5 test photos (`IoU 0.9992-0.999996`, `MAE <= 0.000043`). See [BENCHMARKS.md](BENCHMARKS.md) for per-photo results, methodology, and zero-network verification.

## Install

| Platform | Requirements |
| --- | --- |
| **Linux** | x86-64, glibc, and a Vulkan 1.2 driver (`libvulkan.so.1`) supporting FP16, INT8, and buffer device addresses |
| **Mac** | Apple Silicon (`arm64`) and macOS with Metal |

`ffmpeg` and `ffprobe` are needed only for video mode. The FP16 weights file is a separate 84.0 MiB download shared across both platforms.

```sh
platform=$([ "$(uname)" = Linux ] && echo linux-x86_64 || echo macos-arm64)
mkdir brmbg && cd brmbg
curl -fsSL "https://github.com/lautalom/brmbg/releases/download/v0.1.0/brmbg-0.1.0-$platform.tar.gz" | tar xz
curl -fLO "https://github.com/lautalom/brmbg/releases/download/v0.1.0/isnet-general-use.fp16.rmbg"
./brmbg --model isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png
```

## Usage

Single image (transparent RGBA PNG, solid color, GPU Gaussian bokeh blur, or replacement background):

```sh
./brmbg --model isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png
./brmbg --model isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png --bg "blur:14" --decontaminate --stats
./brmbg --model isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png --bg "#00FF00" --feather 2
./brmbg --model isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png --bg bg.png --raw-alpha mask.png
```

Batch directory (reuses one loaded GPU engine):

```sh
./brmbg --model isnet-general-use.fp16.rmbg --in photos_dir --out out_dir --verify-weights
```

Video (streams raw RGB24 frames out of `ffmpeg` and raw RGBA32 frames back into `ffmpeg`; writes lossless alpha-preserving `qtrle` ARGB in `.mov` for transparent output, or `libx264` `yuv420p` when `--bg` is opaque):

```sh
./brmbg --model isnet-general-use.fp16.rmbg --in clip.mp4 --out out.mov --delta-skip
```

Optional temporal scheduler flags: `--motion-thresh` (default `0.045`), `--edge-thresh` (default `0.065`), `--cut-thresh` (default `0.15`), `--keyframe-interval` (default `15`), `--video-frames <N>`, `--raw-alpha-dir <dir>`.

Benchmark mode:

```sh
./brmbg --model isnet-general-use.fp16.rmbg --bench \
  --bench-dir bench/assets --bench-video bench/assets/clip_1080p_10s.mp4 --video-frames 300 --delta-skip
```

## Architecture

- `pkg/rmbg_core` (`caps: []`, pure Blood): `pkg/image` codec wrapper, `.rmbg` v1 manifest/CRC-32 validator, resize/normalize, NaN/Inf-safe alpha sanitization and feathering, RGBA compositing, `TemporalScheduler`, IoU/MAE metrics, and JSONL benchmark structs.
- `pkg/rmbg_metal` (`caps: []`, `ffi: ["rmbg_metal_*"]`): Cross-platform GPU engine behind a `linear struct MetalEngine` (compile-time leak prevention).
  - macOS (`csrc/metal_engine.m`): Objective-C/Metal backend compiled against `Metal.framework` and `Foundation.framework`. Memory-maps `.rmbg` weights zero-copy with `newBufferWithBytesNoCopy:` (16 KiB aligned) and compiles MSL kernels at runtime via `newLibraryWithSource:` (no `Xcode.app` required).
  - Linux (`csrc/vulkan_engine.c`, `csrc/kernels.comp`): Vulkan 1.2 backend using buffer device addresses, 128-byte push constants, and 25 precompiled SPIR-V compute shaders (including `VK_VALVE_shader_mixed_float_dot_product` variants with portable FP16 fallback). Loads `libvulkan.so.1` at runtime with `dlopen` and compiles against bundled Apache-2.0 Khronos headers (`csrc/vulkan`, `csrc/vk_video`).
- `pkg/rmbg_cli` (`caps: [.Fs, .Stdio, .Env, .Process, .Clock]`, no `.Net`): CLI for single images, batch directories, streaming `ffmpeg` video, `--bg blur:<r>`, `--decontaminate`, `--stats`, and `--bench` JSONL output.

## Zero-network guarantee

All three packages omit `.Net` in `package.blood`, so the Blood compiler rejects any code that requests `std.sys.Net`.

- macOS `otool -L ./brmbg`: links only `Metal`, `Foundation`, `CoreFoundation`, `libobjc`, and `libSystem`.
- Linux `ldd ./brmbg`: links only `libc.so.6`, `linux-vdso.so.1`, and `ld-linux-x86-64.so.2`.
- `nm -u` (macOS) and `nm -D` (Linux) find zero socket, DNS, HTTP, TLS, or URL symbols.
- Tested under `sandbox-exec -p "(version 1)(allow default)(deny network*)"` on macOS.

## Build from source

Requires Blood `v0.0.28`. On macOS, install Command Line Tools; on Linux, install `glslc` (from `shaderc`) and a C compiler.

```sh
git clone https://github.com/lautalom/brmbg
cd brmbg
blood check
blood lint
blood test
./tools/build.sh
```

`tools/build.sh` runs `tools/shaders.sh` on Linux to compile `pkg/rmbg_metal/csrc/kernels.comp` into SPIR-V headers, then runs `blood build rmbg.cli.main --release --opt z --lto full -o ./brmbg`.

## Model, weights export, and license

Code is licensed under Apache License 2.0 ([LICENSE](LICENSE)). Third-party attributions are in [NOTICE](NOTICE).

Weights are exported from `isnet-general-use.onnx` (`xuebinqin/DIS`, Apache-2.0, `md5: fc16ebd8b0c10d971d3513d564d01e29`). See [docs/WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md) for the `.rmbg` v1 format and [docs/ENV.md](docs/ENV.md) for recorded build environments. To re-export weights locally:

```sh
uv venv --python 3.12 bench/.venv
uv pip install --python bench/.venv/bin/python "rembg[cpu]" "numpy<2.3" onnx onnxruntime pillow
curl -fsSL "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx" \
  -o weights/isnet-general-use.onnx
bench/.venv/bin/python scripts/export_isnet.py
```
