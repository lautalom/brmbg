// Passes engine_core.c shares with the quality benches in bench/, which feed them their own
// masks. They record into a frame the caller has begun.
#ifndef RMBG_ENGINE_CORE_H
#define RMBG_ENGINE_CORE_H

#include "engine_backend.h"

#define RMBG_DECON_MAX_LEVELS 32

// The decontamination pyramid: level 0 is a quarter of the frame, each next one half of that,
// down to 1x1, at 32 bytes per texel. RMBG_BUF_DECON holds them back to back.
typedef struct {
    int count;
    uint32_t w[RMBG_DECON_MAX_LEVELS], h[RMBG_DECON_MAX_LEVELS];
    uint64_t off[RMBG_DECON_MAX_LEVELS], bytes;
} RmbgDeconLevels;

typedef struct {
    uint32_t w, h, ch;
} RmbgSize;

// What the matte is composited over, after a blurred background became an image.
typedef struct {
    uint32_t buf, mode, rgb, w, h;
} RmbgBackdrop;

RmbgDeconLevels rmbg_decon_levels(uint32_t w, uint32_t h);

// Bytes RMBG_BUF_REFINE needs for a probability map of this size.
uint64_t rmbg_refine_bytes(uint32_t prob_w, uint32_t prob_h);

// Upsamples the probability map to the frame, with the edge refinement or without, and writes
// RMBG_BUF_OUT_ALPHA and/or RMBG_BUF_OUT_RGBA. `stretch` scales by RMBG_BUF_MINMAX first.
void rmbg_record_matte(RmbgGpu *g, uint32_t prob_buf, uint32_t prob_w, uint32_t prob_h, RmbgSize src,
                       const RmbgBackdrop *bg, bool refine, bool stretch, float max_px_inv,
                       bool write_rgba, bool write_alpha);

// Composites RMBG_BUF_OUT_ALPHA into RMBG_BUF_OUT_RGBA: decontamination (when `decon` is not
// NULL), then feathering, then the backdrop. The colours come from the unfeathered alpha,
// because that is what tells pure pixels from mixed ones.
void rmbg_record_finish(RmbgGpu *g, RmbgSize src, const RmbgBackdrop *bg, const RmbgDeconLevels *decon,
                        uint32_t feather, bool write_rgba);

#endif
