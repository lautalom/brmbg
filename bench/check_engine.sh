#!/bin/bash
# Checks argument handling and frame state in the GPU engine's C interface.
# Run after tools/build.sh. MODEL overrides the weights.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
csrc="$root/pkg/rmbg_metal/csrc"
mkdir -p "$root/scratch"
bin="$(mktemp "$root/scratch/check_engine.XXXXXX")"
trap 'rm -f "$bin"' EXIT
if [ "$(uname)" = Darwin ]; then
    clang -O1 -g -fobjc-arc -I"$csrc" "$root/bench/check_engine.c" "$csrc/metal_engine.m" -framework Metal -framework Foundation -o "$bin"
else
    cc -O1 -g -I"$csrc" "$root/bench/check_engine.c" "$csrc/vulkan_engine.c" -ldl -lm -lpthread -o "$bin"
fi
"$bin" "${MODEL:-$root/weights/isnet-general-use.fp16.rmbg}"
