# rmbg.blood

Local image and video background removal written in Blood (`v0.0.28`) with Apple Metal FP16 compute kernels. No Python runtime, OpenCV, Docker image, or network access is used at runtime.

The stripped/release binary on macOS arm64 is 804,295 bytes (785.4 KiB), excluding the external 84.0 MiB FP16 weights file. PNG/JPEG decoding and RGBA/grayscale PNG encoding use Blood's pure `pkg/image` package (`caps: []`); all C/Objective-C/Metal code is isolated in `pkg/rmbg_metal/csrc/metal_engine.m`.

## Architecture

- `pkg/rmbg_core` (`caps: []`, pure Blood): `pkg/image` codec wrapper, `.rmbg` v1 manifest/CRC-32 validator, bilinear resize/normalize, NaN/Inf-safe alpha sanitization and feathering, RGBA compositing, `TemporalScheduler`, IoU/MAE metrics, and JSONL benchmark structs.
- `pkg/rmbg_metal` (`caps: []`, `ffi: ["rmbg_metal_*"]`): Objective-C/Metal shim compiled against `Metal.framework` and `Foundation.framework`. Memory-maps `.rmbg` weights zero-copy with `newBufferWithBytesNoCopy:` (16 KiB Apple Silicon page alignment), allocates 13 reusable `MTLResourceStorageModePrivate` activation slots (187.25 MiB), and compiles 18 MSL kernels at runtime via `newLibraryWithSource:` (no `Xcode.app` required).
- `pkg/rmbg_cli` (`caps: [.Fs, .Stdio, .Env, .Process, .Clock]`, no `.Net`): CLI for single image, batch directory, streaming `ffmpeg` video, and `--bench` JSONL output.

## Model and license

Weights are exported from `isnet-general-use.onnx` (`xuebinqin/DIS`, Apache-2.0 license, distributed via `danielgatis/rembg` releases, `md5: fc16ebd8b0c10d971d3513d564d01e29`). Weight files are gitignored and stored under `weights/`.

See [docs/WEIGHT_FORMAT.md](docs/WEIGHT_FORMAT.md) for the `.rmbg` v1 binary specification and [docs/ENV.md](docs/ENV.md) for the recorded build environment.

## Build

Requires macOS on Apple Silicon with Command Line Tools (or Xcode), Blood `v0.0.28`, and `ffmpeg`/`ffprobe` (needed only for video mode).

```sh
blood check
blood test
blood build rmbg.cli.main --release --opt z --lto full -o ./rmbg.blood
```

## Export weights (dev-only)

Using the isolated `uv` Python 3.12 environment:

```sh
uv venv --python 3.12 bench/.venv
uv pip install --python bench/.venv/bin/python "rembg[cpu]" "numpy<2.3" onnx onnxruntime pillow
curl -fsSL "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx" \
  -o weights/isnet-general-use.onnx
bench/.venv/bin/python scripts/export_isnet.py
```

The exporter prunes unused auxiliary heads, preserves the already-folded BatchNorm parameters from ONNX, assigns static activation slots via liveness analysis, packs FP16 weights for `simdgroup_matrix` implicit-GEMM, writes IEEE CRC-32 checksums, pads to 16 KiB pages, and verifies the emitted graph against ONNX Runtime FP32 (`MAE = 0.000006`, `IoU = 0.999998` on `01_portrait_hair.jpg`).

## Usage

Single image (transparent RGBA PNG, solid color, or replacement background):

```sh
./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png
./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png --bg "#00FF00" --feather 2
./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in photo.jpg --out cut.png --bg bg.png --raw-alpha mask.png
```

Batch directory (reuses one mmap-backed Metal engine):

```sh
./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in photos_dir --out out_dir --verify-weights
```

Video (streams raw RGB24 frames out of `ffmpeg` and raw RGBA32 frames back into `ffmpeg` via Blood `std.sys.spawn_io` pipes; uses lossless alpha-preserving `qtrle` ARGB in `.mov` for transparent output, or `libx264` `yuv420p` when `--bg` is opaque):

```sh
./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --in clip.mp4 --out out.mov --delta-skip
```

Optional temporal scheduler flags: `--motion-thresh` (default `0.045`), `--edge-thresh` (default `0.065`), `--cut-thresh` (default `0.15`), `--keyframe-interval` (default `15`), `--video-frames <N>`, `--raw-alpha-dir <dir>`.

Benchmark mode:

```sh
./rmbg.blood --model weights/isnet-general-use.fp16.rmbg --bench \
  --bench-dir bench/assets --bench-video bench/assets/clip_1080p_10s.mp4 --video-frames 300 --delta-skip
```

See [BENCHMARKS.md](BENCHMARKS.md) for measured results, quality metrics, and zero-network verification output.
