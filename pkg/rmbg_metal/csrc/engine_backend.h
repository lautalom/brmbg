// The seam between engine_core.c and a GPU. A program links exactly one adapter:
// vulkan_engine.c, metal_engine.m, or the recording fake in bench/check_engine_host.c.
//
// engine_core.c owns the model file, argument checks, frame state and the order of the passes.
// An adapter owns the device, the buffers and the command stream, and knows nothing about them.
#ifndef RMBG_ENGINE_BACKEND_H
#define RMBG_ENGINE_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct RmbgGpu RmbgGpu;

// A kernel takes its buffers in order, then one block of 32-bit parameters.
typedef enum {
    RMBG_K_FP16_ADD_ONE,
    RMBG_K_LANCZOS_H,
    RMBG_K_LANCZOS_V,
    RMBG_K_CONV_IN,
    RMBG_K_CONV_OUT1,
    RMBG_K_CONV_HALO_N64,
    RMBG_K_CONV_TILED,
    RMBG_K_MAXPOOL,
    RMBG_K_UPSAMPLE_V4,
    RMBG_K_UPSAMPLE_S,
    RMBG_K_CONCAT,
    RMBG_K_ADD,
    RMBG_K_RESET_MM,
    RMBG_K_SIGMOID_MM,
    RMBG_K_COMPOSITE,
    RMBG_K_COMPOSITE_REFINE,
    RMBG_K_BLUR_H,
    RMBG_K_BLUR_V,
    RMBG_K_FEATHER_H,
    RMBG_K_FEATHER_V,
    RMBG_K_APPLY_COMPOSITE,
    RMBG_K_LUMA,
    RMBG_K_MOTION,
    RMBG_K_COMPOSE,
    RMBG_K_STATS,
    RMBG_K_WARP,
    RMBG_K_SMOOTH,
    RMBG_K_REFINE_DOWN,
    RMBG_K_REFINE_COLOR,
    RMBG_K_REFINE_FIT,
    RMBG_K_REFINE_MEAN,
    RMBG_K_DECON_SEED,
    RMBG_K_DECON_REDUCE,
    RMBG_K_DECON_FILL,
    RMBG_K_COUNT
} RmbgKernel;

typedef enum {
    RMBG_BUF_WEIGHTS,
    RMBG_BUF_MINMAX,
    RMBG_BUF_STATS,
    RMBG_BUF_SRC,
    RMBG_BUF_BG,
    RMBG_BUF_OUT_RGBA,
    RMBG_BUF_OUT_ALPHA,
    RMBG_BUF_TMP_ALPHA,
    RMBG_BUF_LANCZOS_TMP,
    RMBG_BUF_REFINE,
    RMBG_BUF_DECON,
    RMBG_BUF_BLUR_TMP,
    RMBG_BUF_BLUR_DST,
    RMBG_BUF_LUMA_CUR,
    RMBG_BUF_LUMA_PREV,
    RMBG_BUF_MOTION,
    RMBG_BUF_FIELD_CUR,
    RMBG_BUF_FIELD_PREV,
    RMBG_BUF_PREV_SRC,
    RMBG_BUF_PREV_ALPHA,
    RMBG_BUF_KEY_SRC,
    RMBG_BUF_KEY_ALPHA,
    RMBG_BUF_SLOT0,  // activation slot i is RMBG_BUF_SLOT0 + i
    RMBG_MAX_BUFS = RMBG_BUF_SLOT0 + 256
} RmbgBuf;

// Eight bytes per buffer plus the parameters: what every Vulkan device takes as push constants.
enum { RMBG_MAX_ARG_BYTES = 128 };

typedef struct {
    uint32_t buf;
    uint64_t offset;
} RmbgBind;

typedef struct {
    uint32_t buf;
    void *to;
    uint64_t bytes;
} RmbgRead;

// Opens the default device and builds every kernel. NULL and a message in `err` on failure.
RmbgGpu *rmbg_gpu_open(char *err, size_t err_cap);
void rmbg_gpu_close(RmbgGpu *g);
const char *rmbg_gpu_name(const RmbgGpu *g);

// Fills RMBG_BUF_WEIGHTS from a page-aligned mapping of `len` bytes, a multiple of 16384.
// *keeps_map says whether the GPU goes on reading the mapping until rmbg_gpu_close.
bool rmbg_gpu_load_weights(RmbgGpu *g, const void *map, size_t len, bool *keeps_map, char *err, size_t err_cap);

// Makes `buf` at least `bytes` long, losing its contents if it has to grow. `cpu` is needed for
// upload and for reading back. Only between frames.
bool rmbg_gpu_reserve(RmbgGpu *g, uint32_t buf, uint64_t bytes, bool cpu);

// One frame: begin, then uploads, runs and copies, then finish. Every run sees the writes of
// everything recorded before it. Copies in a row may overlap in time, so they must not depend
// on each other.
bool rmbg_gpu_begin(RmbgGpu *g);
void rmbg_gpu_upload(RmbgGpu *g, uint32_t buf, const void *data, uint64_t bytes);
void rmbg_gpu_copy(RmbgGpu *g, uint32_t from, uint32_t to, uint64_t bytes);
// x, y and z count invocations; the adapter divides them into workgroups.
void rmbg_gpu_run(RmbgGpu *g, RmbgKernel kernel, const RmbgBind *binds, int bind_count,
                  const void *params, uint32_t param_bytes, uint32_t x, uint32_t y, uint32_t z);
// Submits, waits, and copies out the results. out_gpu_ms may be NULL.
bool rmbg_gpu_finish(RmbgGpu *g, const RmbgRead *reads, int read_count, float *out_gpu_ms, char *err, size_t err_cap);

#endif
