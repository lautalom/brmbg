# Environment

Recorded on 2026-12-30.

## Apple M6 Mac (macOS arm64, Metal)

- Machine: Apple M6 (`arm64`, `T8152`, 12 CPU cores, 12 GPU cores, Metal 4 support)
- Memory: 34,359,738,368 bytes (32 GiB unified RAM)
- OS: macOS 27.3.1 (build `26C91`), Darwin 27.3.0
- C compiler: Apple clang 21.0.0 (`clang-2100.5.3.3`), target `arm64-apple-darwin27.3.0`
- Developer directory: `/Library/Developer/CommandLineTools` (no `Xcode.app` installed; MSL shaders compile at runtime via `[MTLDevice newLibraryWithSource:options:error:]`)
- Blood toolchain: `blood 0.0.28 (#43475fb3, store vintage #b6a0044a)` (tag `v0.0.28`, commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`)
- Supporting tools: `uv 0.14.0`, `ffmpeg 9.1`

## Linux x86-64 (AMD Radeon 890M, Vulkan 1.2)

- CPU / GPU: AMD Ryzen AI 9 HX 370 w/ Radeon 890M (24 logical CPUs, `RADV STRIX1`)
- Memory: 31,113,867,264 bytes (29.0 GiB RAM)
- OS: Linux `7.3.10-6-omarchy` `x86_64` (Omarchy)
- Vulkan stack: `vulkan-radeon 1:26.3.1-3` (Mesa RADV), `vulkan-icd-loader 1.4.363.0-1` (loaded dynamically via `dlopen("libvulkan.so.1")`)
- Shader compiler (build-time only): `glslc 2026.4` (`--target-env=vulkan1.2`)
- Bundled headers: Khronos Vulkan Headers `v1.3.296` (Apache-2.0, `pkg/rmbg_metal/csrc/vulkan` and `pkg/rmbg_metal/csrc/vk_video`)
- C compiler: GCC `16.2.1`
- Blood toolchain: `blood 0.0.28 (#de7e0ab5, store vintage #b6a0044a)` (tag `v0.0.28`)
- Supporting tools: `ffmpeg n9.1`

## Shared model target

- Model: `ISNet-general-use` (`xuebinqin/DIS`, Apache-2.0 license, `rembg -m isnet-general-use`)
- ONNX FP32 weights: `178,648,008` bytes (`md5: fc16ebd8b0c10d971d3513d564d01e29`)
- Exported `.rmbg` v1 FP16 weights: `88,096,768` bytes (84.02 MiB)
