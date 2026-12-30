# Environment

Recorded on 2026-12-30 on host `macm6`.

- Machine: Apple M6 (`arm64`, `T8152`, 12 CPU cores: 2 performance / 4 efficiency reported via `hw.perflevel*`, 12 GPU cores, Metal 4 support reported by `system_profiler SPDisplaysDataType`)
- Memory: 34359738368 bytes (32 GiB unified RAM)
- OS: macOS 27.3.1 (build `26C91`), Darwin 27.3.0
- C compiler: Apple clang version 21.0.0 (`clang-2100.5.3.3`), target `arm64-apple-darwin27.3.0`
- Developer directory: `/Library/Developer/CommandLineTools` (no `Xcode.app` installed)
- Offline Metal compiler (`xcrun -sdk macosx metal`): unavailable in CommandLineTools; `Metal.framework`, `MetalPerformanceShaders.framework`, `MetalPerformanceShadersGraph.framework`, and `Accelerate.framework` headers are present in `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk`. Runtime MSL compilation uses `[MTLDevice newLibraryWithSource:options:error:]`.
- Blood toolchain: `blood 0.0.28 (#43475fb3, store vintage #b6a0044a)` (SHA-256 verified from `blood-0.0.28-macos-arm64.tar.gz`, GitHub release tag `v0.0.28`, target commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`)
- Supporting tools: `uv 0.14.0`, `ffmpeg 9.1` (Homebrew)
- Model target: `ISNet-general-use` (`xuebinqin/DIS`, Apache-2.0 license, `rembg -m isnet-general-use`)
