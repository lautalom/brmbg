// Runs the engine's matte passes on masks from edge_quality.py and decontaminate_quality.py,
// through the same functions the engine records them with. Loaded by pass_hook.py.
#include <string.h>
#include "engine_core.h"
#include "metal_engine.h"

static RmbgGpu *gpu;

static bool ready(RmbgSize s) {
    char err[256];
    if (!gpu) gpu = rmbg_gpu_open(err, sizeof(err));
    uint64_t pix = (uint64_t)s.w * s.h;
    return gpu && rmbg_gpu_reserve(gpu, RMBG_BUF_MINMAX, 16, false) && rmbg_gpu_reserve(gpu, RMBG_BUF_BG, 16, false) &&
           rmbg_gpu_reserve(gpu, RMBG_BUF_SRC, pix * s.ch, true) && rmbg_gpu_reserve(gpu, RMBG_BUF_OUT_ALPHA, pix, true) &&
           rmbg_gpu_reserve(gpu, RMBG_BUF_OUT_RGBA, pix * 4u, true);
}

// Upsamples an n x n probability map to the frame, with or without --refine-edges.
int upsample_hook(const uint8_t *src, uint32_t w, uint32_t h, uint32_t ch, const float *prob, uint32_t n, int refine, uint8_t *out_alpha) {
    RmbgSize s = { w, h, ch };
    uint64_t prob_bytes = (uint64_t)n * n * 4u;
    if (!ready(s) || !rmbg_gpu_reserve(gpu, RMBG_BUF_SLOT0, prob_bytes, true) ||
        !rmbg_gpu_reserve(gpu, RMBG_BUF_REFINE, rmbg_refine_bytes(n, n), false) || !rmbg_gpu_begin(gpu)) return -1;
    rmbg_gpu_upload(gpu, RMBG_BUF_SRC, src, (uint64_t)w * h * ch);
    rmbg_gpu_upload(gpu, RMBG_BUF_SLOT0, prob, prob_bytes);
    RmbgBackdrop bg = { RMBG_BUF_BG, RMBG_BG_TRANSPARENT, 0, 0, 0 };
    rmbg_record_matte(gpu, RMBG_BUF_SLOT0, n, n, s, &bg, refine != 0, false, 1.0f / 255.0f, false, true);
    RmbgRead read = { RMBG_BUF_OUT_ALPHA, out_alpha, (uint64_t)w * h };
    return rmbg_gpu_finish(gpu, &read, 1, NULL, NULL, 0) ? 0 : -2;
}

// Decontaminates an RGB frame with the given alpha. out_rgba gets the estimated foreground colour.
int decontaminate_hook(const uint8_t *src, const uint8_t *alpha, uint32_t w, uint32_t h, uint8_t *out_rgba) {
    RmbgSize s = { w, h, 3 };
    RmbgDeconLevels levels = rmbg_decon_levels(w, h);
    if (!ready(s) || !rmbg_gpu_reserve(gpu, RMBG_BUF_DECON, levels.bytes, false) || !rmbg_gpu_begin(gpu)) return -1;
    rmbg_gpu_upload(gpu, RMBG_BUF_SRC, src, (uint64_t)w * h * 3u);
    rmbg_gpu_upload(gpu, RMBG_BUF_OUT_ALPHA, alpha, (uint64_t)w * h);
    RmbgBackdrop bg = { RMBG_BUF_BG, RMBG_BG_TRANSPARENT, 0, 0, 0 };
    rmbg_record_finish(gpu, s, &bg, &levels, 0, true);
    RmbgRead read = { RMBG_BUF_OUT_RGBA, out_rgba, (uint64_t)w * h * 4u };
    return rmbg_gpu_finish(gpu, &read, 1, NULL, NULL, 0) ? 0 : -2;
}
