#ifndef RMBG_METAL_ENGINE_H
#define RMBG_METAL_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle managed by C/Obj-C shim.
typedef struct RmbgMetalEngine RmbgMetalEngine;

// Legacy Phase 0 smoke test (kept for diagnostics).
int32_t rmbg_metal_smoke_test(uint8_t *out_buf, size_t out_cap, float *out_sum);

// Opens and mmaps a .rmbg v1 weight file, validates header/tables/CRC32,
// wraps weights zero-copy in an MTLBuffer, compiles MSL kernels, and allocates
// reusable static activation buffers.
// Returns 0 on success, negative error code on failure; writes detail message into err_buf.
int32_t rmbg_metal_open(
    const uint8_t *weights_path_utf8,
    size_t path_len,
    uint64_t *out_handle,
    uint8_t *err_buf,
    size_t err_cap
);

// Closes engine, releases Metal buffers and unmaps weights.
void rmbg_metal_close(uint64_t handle);

// Copies Metal device name (UTF-8, NUL-terminated) into out_buf. Returns bytes written.
int32_t rmbg_metal_device_name(uint64_t handle, uint8_t *out_buf, size_t out_cap);

// Copies model input_w, input_h, file_size_bytes, activation_arena_bytes, op_count.
int32_t rmbg_metal_info(
    uint64_t handle,
    uint32_t *out_meta5, // [input_w, input_h, op_count, tensor_count, num_slots]
    uint64_t *out_bytes2 // [weights_bytes, arena_bytes]
);

// Runs full neural inference on RGB24 or RGBA32 input frame (src_ch = 3 or 4).
// bg_mode: 0 = transparent (straight RGBA), 1 = solid RGB, 2 = background image RGBA.
// bg_rgb_packed: (r << 16) | (g << 8) | b for bg_mode == 1.
// bg_rgba: optional background RGBA image of size bg_w * bg_h * 4 for bg_mode == 2.
// out_rgba: optional output buffer of size src_w * src_h * 4 (pass NULL to skip).
// out_alpha: optional output buffer of size src_w * src_h (pass NULL to skip).
// feather_radius: 0 disables; >0 applies separable box blur to alpha matte on GPU.
// save_as_keyframe: if nonzero, caches 128x72 luma+chroma thumb + alpha matte for delta-skip.
// out_gpu_ms: optional GPU command buffer execution time in ms.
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
    uint32_t save_as_keyframe,
    uint8_t *out_rgba,
    uint64_t out_rgba_cap,
    uint8_t *out_alpha,
    uint64_t out_alpha_cap,
    float *out_gpu_ms
);

// Evaluates downsampled motion metrics against the last saved keyframe.
// Writes [mean_abs_diff, edge_band_diff, max_block_diff] into out_stats3 (all in [0, 1]).
// Returns 0 on success, negative on error (e.g. no keyframe yet).
int32_t rmbg_metal_video_diff(
    uint64_t handle,
    const uint8_t *src_pixels,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_ch,
    float *out_stats3,
    float *out_gpu_ms
);

// Low-motion delta path: warps the previous alpha matte using local block-match flow
// guided by current frame RGB edges, refines the narrow boundary band, and composites.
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
    uint8_t *out_rgba,
    uint64_t out_rgba_cap,
    uint8_t *out_alpha,
    uint64_t out_alpha_cap,
    float *out_gpu_ms
);

// Returns last error message for an engine (or empty string).
int32_t rmbg_metal_last_error(uint64_t handle, uint8_t *out_buf, size_t out_cap);

// Optional minimal image I/O helpers (enabled if RMBG_WITH_STB_IMAGE is used later).
// Unused when pure Blood pkg/image is selected.

#ifdef __cplusplus
}
#endif

#endif

// Returns process peak resident set size in bytes (via getrusage RUSAGE_SELF).
uint64_t rmbg_metal_peak_rss_bytes(void);
