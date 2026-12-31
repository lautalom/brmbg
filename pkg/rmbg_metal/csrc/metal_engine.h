#ifndef RMBG_METAL_ENGINE_H
#define RMBG_METAL_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RmbgMetalEngine RmbgMetalEngine;

// Bit flags for rmbg_metal_infer / rmbg_metal_video_delta_refine `effect_flags`.
#define RMBG_EFFECT_DECONTAMINATE (1u << 0)
#define RMBG_EFFECT_REFINE_EDGES  (1u << 1)
// rmbg_metal_infer only: out_alpha holds the matte on entry. The model is not run; blur,
// feather, decontaminate and the composite are applied to that matte.
#define RMBG_EFFECT_SUPPLIED_MASK (1u << 2)

// Background modes for `bg_mode`.
#define RMBG_BG_TRANSPARENT 0u
#define RMBG_BG_SOLID_RGB   1u
#define RMBG_BG_IMAGE_RGBA  2u
#define RMBG_BG_BLUR_SOURCE 3u

// Arguments the shaders could not handle: they index with 32 bits, sample the background
// without a size check, and loop over the feather radius.
static inline int rmbg_bad_composite_args(
    uint32_t src_w, uint32_t src_h, uint32_t input_w, uint32_t bg_mode,
    const uint8_t *bg_rgba, uint32_t bg_w, uint32_t bg_h, uint32_t feather_radius, const uint8_t *out_rgba
) {
    if ((uint64_t)src_w * src_h > UINT32_MAX / 4u || (uint64_t)src_h * input_w > UINT32_MAX) return 1;
    if (feather_radius > 4096u || bg_mode > RMBG_BG_BLUR_SOURCE) return 1;
    if (bg_mode != RMBG_BG_IMAGE_RGBA || !out_rgba) return 0;
    return !bg_rgba || bg_w == 0u || bg_h == 0u || (uint64_t)bg_w * bg_h > UINT32_MAX / 4u;
}

int32_t rmbg_metal_smoke_test(uint8_t *out_buf, size_t out_cap, float *out_sum);

int32_t rmbg_metal_open(
    const uint8_t *weights_path_utf8,
    size_t path_len,
    uint64_t *out_handle,
    uint8_t *err_buf,
    size_t err_cap
);

void rmbg_metal_close(uint64_t handle);

int32_t rmbg_metal_device_name(uint64_t handle, uint8_t *out_buf, size_t out_cap);

int32_t rmbg_metal_info(
    uint64_t handle,
    uint32_t *out_meta5,
    uint64_t *out_bytes2
);

int32_t rmbg_metal_infer(
    uint64_t handle,
    const uint8_t *src_pixels,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_ch,
    uint32_t bg_mode,
    uint32_t bg_rgb_packed,
    const uint8_t *bg_rgba,
    uint32_t bg_w,
    uint32_t bg_h,
    uint32_t feather_radius,
    uint32_t effect_flags,
    uint32_t save_as_keyframe,
    uint8_t *out_rgba,
    uint64_t out_rgba_cap,
    uint8_t *out_alpha,
    uint64_t out_alpha_cap,
    float *out_gpu_ms
);

// Temporal alpha filter for video. cut_thresh > 0 enables it for later infer and
// delta_refine calls and forgets the previous frame; 0 disables it.
int32_t rmbg_metal_video_set_smooth(uint64_t handle, float cut_thresh);

// Estimates motion to the last keyframe. out_stats4 = mean motion-compensated
// residual, residual on matte-edge blocks, badly matched / foreground blocks,
// mid-alpha share of the warped matte.
// delta_refine must follow a video_diff on the same frame.
int32_t rmbg_metal_video_diff(
    uint64_t handle,
    const uint8_t *src_pixels,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_ch,
    float *out_stats4,
    float *out_gpu_ms
);

int32_t rmbg_metal_video_delta_refine(
    uint64_t handle,
    const uint8_t *src_pixels,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_ch,
    uint32_t bg_mode,
    uint32_t bg_rgb_packed,
    const uint8_t *bg_rgba,
    uint32_t bg_w,
    uint32_t bg_h,
    uint32_t feather_radius,
    uint32_t effect_flags,
    uint8_t *out_rgba,
    uint64_t out_rgba_cap,
    uint8_t *out_alpha,
    uint64_t out_alpha_cap,
    float *out_gpu_ms
);

int32_t rmbg_metal_last_error(uint64_t handle, uint8_t *out_buf, size_t out_cap);

uint64_t rmbg_metal_peak_rss_bytes(void);

#ifdef __cplusplus
}
#endif

#endif
