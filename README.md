# brmbg

Local image and video background removal for Mac and Linux, written in Blood (`v0.0.28`) with Apple Metal and Vulkan 1.2 FP16 compute kernels. It uses no Python runtime, OpenCV, Docker image, or network access.

![Visual comparison of rembg CPU, brmbg cutouts, studio bokeh plus color decontamination, and 10x amplified alpha error](bench/results/showcase_contact_sheet.png)

v0.1.0 measurements:

| Metric (same 5 photos up to 4K + 300-frame 1080p clip) | `brmbg` Linux (Radeon 890M, Vulkan) | `brmbg` Mac (Apple M6, Metal) | `rembg` CoreML (M6) | `rembg` CPU (M6) |
| --- | ---: | ---: | ---: | ---: |
| Binary / venv size (excluding weights) | **1.15 MB** (`1,210,864 B`) | **0.78 MB** (`820,818 B`) | 342.2 MiB | 342.2 MiB |
| Weights (`isnet-general-use`) | **84.0 MiB** FP16 | **84.0 MiB** FP16 | 170.4 MiB FP32 | 170.4 MiB FP32 |
| Cold start (init + warmup) | **350 ms** | **110 ms** | 6,633 ms | 1,316 ms |
| Single-image median (5 photos) | **286 ms** (`138-156 ms` standalone) | **86 ms** | 204 ms | 702 ms |
| Video FPS (1080p, `--delta-skip`) | **8.24 FPS** (`4.75` full) | **17.21 FPS** (`11.90` full) | 6.05 FPS | 1.48 FPS |
| Peak RSS (full bench run) | **169 MiB** | **409 MiB** | 2,742 MiB | 3,147 MiB |

Linux Vulkan and macOS Metal match within 1/255 max pixel difference across all 5 test photos (`IoU 0.9992-0.999996`, `MAE <= 0.000043`). The table shows v0.1.0; numbers for the unreleased v2 code are in [BENCHMARKS.md](BENCHMARKS.md#v2-unreleased). See [BENCHMARKS.md](BENCHMARKS.md) for per-photo results, methodology, and zero-network verification.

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

The v0.1.0 download has none of the options marked (v2). They need a build from source.

### Photos

```sh
./brmbg --in photo.jpg --out cut.png
./brmbg --in photo.jpg --out cut.webp --decontaminate --stats
./brmbg --in photo.jpg --out cut.png --bg "blur:14"
./brmbg --in photo.jpg --out cut.png --bg "#00FF00" --feather 2
./brmbg --in photo.jpg --out cut.png --bg bg.png --raw-alpha mask.png
./brmbg --in photo.jpg --out card.jpg --bg "#FFFFFF" --quality 85
cat photo.jpg | ./brmbg --in - --out - > cut.png
```

`--model` is optional (v2). Without it, brmbg uses `$BRMBG_MODEL` (an error if that file is missing). If the variable is not set, it looks for `isnet-general-use.fp16.rmbg` next to the executable and in `$XDG_DATA_HOME/brmbg/` (`~/.local/share/brmbg/` by default). In v0.1.0, pass `--model isnet-general-use.fp16.rmbg`.

Input can be JPEG, PNG or WebP (v2), up to 67,108,864 pixels, and EXIF orientation is applied (v2). Output is PNG, or lossless WebP when `--out` ends in `.webp` (v2, 16384 px per side at most). `--in -` and `--out -` (v2) work with single images only. With `--out -`, status text goes to stderr; `--format webp` or `--format jpg` selects the format for stdout.

`--out x.jpg` (v2) writes a JPEG. JPEG has no transparency, so it needs `--bg` with a color, an image or `blur:<r>`. `--quality 1..100` defaults to `92`. Any other extension, such as `.bmp`, is an error unless `--format` is given; a name without an extension is written as PNG.

`--decontaminate` removes the old background's color from soft edges such as hair and fur, for photos and video. It does not change the mask, so background the mask keeps as solid subject stays. In v2 it was rewritten and has a much stronger effect. It can flatten detail in areas the mask leaves half transparent.

`--refine-edges` (v2, also for video) uses the full-resolution photo to sharpen the edge of the 1024x1024 mask. It helps with thin, high-contrast detail such as jewelry, window frames and stray hairs. Where the subject and background have similar colors it can leave a ragged edge, so it is off by default.

### Small subjects and picking one subject (v2)

```sh
./brmbg --in photo.jpg --out bird.png --zoom
./brmbg --in photo.jpg --out taxi.png --region 200,2480,650,290
```

- `--zoom` runs the model a second time on a crop around the subject when that gives the subject at least 1.5 times more of the model's resolution per side. If the subject is larger, or the second pass drops a separate subject the first one found, the output is the same as without `--zoom`. It can drop things attached to the subject, such as the post a bird sits on. It adds one more model run when it applies, and it cannot recover a subject the first pass missed.
- `--region X,Y,W,H` keeps only the subject found in that rectangle, in pixels of the photo as a viewer shows it. Everything outside is transparent or shows `--bg`. If the rectangle cuts through a subject, the cutout ends in a straight line there, so leave some room. In a batch the same rectangle applies to every photo.

Both work for photos and batches, not video, and cannot be combined.

### Product photos (v2)

```sh
./brmbg --in photo.jpg --out shop.png --canvas 2000x2000 --pad 8% --shadow --bg "#FFFFFF"
./brmbg --in photo.jpg --out cut.png --trim --pad 40
```

- `--trim` crops to the subject.
- `--pad N` or `--pad N%` adds a margin. The percentage is of the longer side of the photo (after `--trim`), or of the shorter side of `--canvas`.
- `--canvas WxH` fits the subject, centered, into an exact size of up to 64 megapixels. Small subjects are enlarged.
- `--shadow` adds a soft drop shadow. `--shadow-opacity` sets its strength (default `0.35`).

`--bg` fills the padding and the canvas. `--bg blur:<r>` works with `--trim` only. These options work for photos and batches, and `--raw-alpha` masks keep the source size.

### Batches

```sh
./brmbg --in photos_dir --out out_dir --format webp
```

One engine is loaded for the whole directory. A file that fails is reported on stderr and the rest continue; the exit code is 1 if any failed (v2). `--format jpg` with `--bg` writes JPEGs. When two inputs would write the same name, such as `a.jpg` and `a.png`, they become `a_jpg.png` and `a_png.png` (v2). brmbg refuses to overwrite an input (v2).

### Video

```sh
./brmbg --in clip.mp4 --out out.mov --delta-skip
./brmbg --in clip.mp4 --out out.webm --smooth
./brmbg --in clip.mp4 --out out.mp4 --bg "#FFFFFF"
```

Needs `ffmpeg` and `ffprobe`. Input and output are local files, not URLs. In v2, source audio is kept (copied when the container accepts the codec, otherwise converted), rotated phone clips come out upright, and an `ffmpeg` failure gives a nonzero exit code with its error text.

`--codec auto|prores|vp9|qtrle|h264` (v2) sets the video codec:

| Output | Transparent | Opaque `--bg` |
| --- | --- | --- |
| `.mov` | ProRes 4444 (`qtrle` for lossless) | H.264 |
| `.webm` | VP9 with alpha | VP9 |
| `.mkv` | VP9 with alpha | H.264 |
| `.mp4`, `.avi` | not possible | H.264 |

In v0.1.0, transparent `.mov` output was always `qtrle`. To read VP9 alpha back with `ffmpeg`, put `-c:v libvpx-vp9` before `-i`. Processing is 8-bit with no HDR tone mapping, and variable-frame-rate input is written at a constant rate.

`--delta-skip` runs the network on keyframes only and moves the last mask along the estimated motion in between. `--smooth` (v2) blends each mask with the previous one along the motion to reduce flicker, and resets at scene cuts.

| Flag | Default (v2) | Meaning |
| --- | ---: | --- |
| `--keyframe-interval` | `8` | Longest run of frames between keyframes |
| `--motion-thresh` | `0.03` | Keyframe when badly matched blocks exceed this fraction of the subject |
| `--edge-thresh` | `0.018` | Keyframe when the mean mismatch along the mask edge exceeds this |
| `--uncertain-thresh` | `0.25` | Keyframe when more than this share of the mask is neither clearly in nor out |
| `--cut-thresh` | `0.06` | Mean mismatch treated as a scene cut |

Raising the thresholds is faster and less accurate. Values tuned for v0.1.0 do not carry over, because the thresholds now apply after motion compensation.

`--video-frames N` processes the first N frames. `--raw-alpha-dir <dir>` writes each mask as `frame_000000.png`.

### Benchmark mode

```sh
./brmbg --model isnet-general-use.fp16.rmbg --bench \
  --bench-dir bench/assets --bench-video bench/assets/clip_1080p_10s.mp4 --video-frames 300 --delta-skip
```

## Architecture

- `pkg/rmbg_core` (`caps: []`, pure Blood): image decoding and encoding on top of `pkg/image`, EXIF orientation, the `.rmbg` v1 manifest and CRC-32 validator, and product layouts (trim, padding, canvas, shadow).
- `pkg/rmbg_metal` (`caps: []`, `ffi: ["rmbg_metal_*"]`): the GPU engine. Blood code uses the `Engine` service, which tests replace with a fake. A `linear struct MetalEngine` owns the open engine, so the compiler rejects code that forgets to close it.
  - `csrc/engine_core.c` is shared by both systems: it validates the model file and the arguments, keeps the state between video frames and orders the passes. It drives a GPU through the functions in `csrc/engine_backend.h`.
  - macOS (`csrc/metal_engine.m`): Metal backend compiled against `Metal.framework` and `Foundation.framework`. Memory-maps `.rmbg` weights zero-copy with `newBufferWithBytesNoCopy:` (16 KiB aligned) and compiles MSL kernels at runtime via `newLibraryWithSource:` (no `Xcode.app` required).
  - Linux (`csrc/vulkan_engine.c`, `csrc/kernels.comp`): Vulkan 1.2 backend using buffer device addresses, 128-byte push constants, and 36 precompiled SPIR-V compute shaders (including `VK_VALVE_shader_mixed_float_dot_product` variants with portable FP16 fallback). Loads `libvulkan.so.1` at runtime with `dlopen` and compiles against bundled Apache-2.0 Khronos headers (`csrc/vulkan`, `csrc/vk_video`).
- `pkg/rmbg_matting` (`caps: []`): cuts out one photo (`cutout.blood`, including `--zoom` and `--region`) or a video frame by frame (`video.blood`, including `--delta-skip`). It has no access to files.
- `pkg/rmbg_cli` (`caps: [.Fs, .Stdio, .Env, .Process, .Clock]`, no `.Net`): `args.blood` reads the flags, `plan.blood` checks them and refuses what cannot work before the engine opens, and the image, video and bench modes run the plan. `video_io.blood` owns the `ffprobe` and `ffmpeg` child processes.

## Zero-network guarantee

All four packages omit `.Net` in `package.blood`, so the Blood compiler rejects any code that requests `std.sys.Net`.

- macOS `otool -L ./brmbg`: links only `Metal`, `Foundation`, `CoreFoundation`, `libobjc`, and `libSystem`.
- Linux `ldd ./brmbg`: links only `libc.so.6`, `linux-vdso.so.1`, and `ld-linux-x86-64.so.2`.
- `nm -u` (macOS) and `nm -D` (Linux) find zero socket, DNS, HTTP, TLS, or URL symbols.
- Tested under `sandbox-exec -p "(version 1)(allow default)(deny network*)"` on macOS.

## Build from source

Requires Blood `v0.0.28`. On macOS, install Command Line Tools; on Linux, install `glslc` (from `shaderc`) and a C compiler.

```sh
git clone https://github.com/lautalom/brmbg
cd brmbg
./tools/build.sh
blood check
blood lint
blood test
```

Build first on Linux: `blood test` needs the generated shader headers. `tools/build.sh` runs `tools/shaders.sh` on Linux to compile `pkg/rmbg_metal/csrc/kernels.comp` into SPIR-V headers, then runs `blood build rmbg.cli.main --release --opt z --lto full -o ./brmbg`.

With the weights and test files in place, `bench/check_images.sh` and `bench/check_video.sh` test the built binary end to end. `bench/check_engine.sh` tests the C engine; with `HOST_ONLY=1` it needs neither a GPU nor the weights.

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
