#!/bin/bash
# Checks the engine in two parts: engine_core.c alone against a fake GPU (needs nothing), then
# the C interface with the real GPU and weights. Run after tools/build.sh.
# MODEL overrides the weights. HOST_ONLY=1 stops after the first part.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
csrc="$root/pkg/rmbg_metal/csrc"
mkdir -p "$root/scratch"
work="$(mktemp -d "$root/scratch/check_engine.XXXXXX")"
trap 'rm -rf "$work"' EXIT
cc -std=gnu11 -Wall -Wextra -g -fsanitize=address,undefined -I"$csrc" \
    "$root/bench/check_engine_host.c" "$csrc/engine_core.c" -o "$work/host"
"$work/host"
[ -z "${HOST_ONLY:-}" ] || exit 0

if [ "$(uname)" = Darwin ]; then
    adapter=("$csrc/metal_engine.m" -fobjc-arc -framework Metal -framework Foundation)
else
    adapter=("$csrc/vulkan_engine.c" -ldl -lpthread)
fi
cc -O1 -g -I"$csrc" "$root/bench/check_engine.c" "$csrc/engine_core.c" "${adapter[@]}" -o "$work/gpu"
"$work/gpu" "${MODEL:-$root/weights/isnet-general-use.fp16.rmbg}"
