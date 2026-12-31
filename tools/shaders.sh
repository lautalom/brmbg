#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/../pkg/rmbg_metal/csrc"
mkdir -p spirv

compile() {
    local name=$1
    shift
    glslc --target-env=vulkan1.2 -mfmt=num "$@" kernels.comp -o "spirv/$name.inc"
}

for kernel in \
    fp16_add_one \
    preprocess_lanczos_h preprocess_lanczos_v \
    conv2d_in_3ch conv2d_out_1ch \
    conv2d_halo_n64 conv2d_tiled \
    maxpool2d_2x2 upsample_vec4 upsample_scalar \
    concat_channels add_fp16 \
    reset_minmax sigmoid_minmax \
    stretch_composite bg_blur_h bg_blur_v \
    feather_h feather_v apply_composite \
    temporal_luma temporal_motion temporal_compose \
    temporal_stats temporal_warp temporal_smooth \
    refine_down refine_color refine_fit refine_mean stretch_composite_refine \
    decon_seed decon_reduce decon_fill; do
    compile "$kernel" -O -D"${kernel^^}" &
done

compile conv2d_halo_n64_dot -O -DCONV2D_HALO_N64 -DMIXED_DOT &
compile conv2d_tiled_dot -O -DCONV2D_TILED -DMIXED_DOT &

fail=0
for job in $(jobs -p); do
    wait "$job" || fail=1
done
exit "$fail"
