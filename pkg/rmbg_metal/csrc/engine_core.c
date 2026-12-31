// Everything about the engine that is not a GPU API: the model file, argument checks, the frame
// state for video, and which passes run in what order. See engine_backend.h for the seam.
#include "engine_core.h"
#include "metal_engine.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#define RMBG_MAGIC "RMBGWT01"
#define RMBG_VERSION 1u
#define RMBG_PAGE_SIZE 16384u
#define RMBG_TENSOR_ALIGN 64u

enum { OP_CONV2D = 1, OP_MAXPOOL2D, OP_UPSAMPLE_BILINEAR, OP_CONCAT, OP_ADD, OP_SIGMOID };

#define FLAG_FUSE_RELU (1u << 0)
#define FLAG_CONV_IN_4CH (1u << 4)
#define FLAG_CONV_OUT_1CH (1u << 5)

// Return codes. Every one but the two for a missing engine leaves a message in last_err.
enum {
    ERR_ARGS = -1,
    ERR_NO_KEYFRAME = -2,
    ERR_MEMORY = -3,
    ERR_GPU = -4,
    ERR_RGBA_CAP = -20,
    ERR_ALPHA_CAP = -21,
    ERR_NO_MATTE = -24,
};

#pragma pack(push, 1)
typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t arch_id;
    uint32_t input_h;
    uint32_t input_w;
    float norm_mean[3];
    float norm_std[3];
    uint32_t tensor_count;
    uint32_t op_count;
    uint32_t num_slots;
    uint32_t header_crc32;
} FileHeader;

typedef struct {
    uint64_t max_bytes;
    uint32_t max_c;
    uint32_t flags;
} SlotDesc;

typedef struct {
    char name[56];
    uint16_t dtype;
    uint16_t ndims;
    uint32_t crc32;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
} TensorDesc;

typedef struct {
    uint16_t op_type;
    uint16_t flags;
    int16_t in0_slot;
    int16_t in1_slot;
    int16_t out_slot;
    int16_t reserved;
    int32_t w_tensor;
    int32_t b_tensor;
    uint16_t kh, kw, sh, sw, ph, pw, dh, dw;
    uint16_t h_in, w_in, c_in;
    uint16_t h_out, w_out, c_out;
    uint16_t in1_c;
    uint16_t pad_bottom, pad_right, groups;
    uint8_t reserved2[8];
} OpDesc;
#pragma pack(pop)

_Static_assert(sizeof(FileHeader) == 64, "header size");
_Static_assert(sizeof(SlotDesc) == 16, "slot size");
_Static_assert(sizeof(TensorDesc) == 96, "tensor size");
_Static_assert(sizeof(OpDesc) == 64, "op size");

// Kernel parameters, mirrored in kernels.comp and in the Metal source.
typedef struct {
    uint32_t src_w, src_h, src_ch, dst_w, dst_h;
    float mean[3], std[3];
    float max_px_inv;
} PreprocessParams;
typedef struct {
    uint32_t h_in, w_in, c_in, h_out, w_out, c_out;
    uint32_t kh, kw, sh, sw, ph, pw, dh, dw;
    uint32_t n_pad, fuse_relu;
} ConvParams;
typedef struct { uint32_t h_in, w_in, c_in, h_out, w_out, c_in1, mode_flags; } ElemParams;
typedef struct {
    uint32_t prob_w, prob_h, dst_w, dst_h, src_ch;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h, write_rgba, write_alpha, stretch;
} CompositeParams;
typedef struct { CompositeParams base; float max_px_inv; } CompositeRefineParams;
typedef struct { CompositeParams base; uint32_t lw, lh, nw, nh, near_px; } ApplyParams;
typedef struct { uint32_t w, h, src_ch, radius; } BlurParams;
typedef struct { uint32_t w, h, radius; } FeatherParams;
typedef struct { uint32_t prob_w, prob_h, src_w, src_h, src_ch, stretch; float max_px_inv; } RefineDownParams;
typedef struct { uint32_t w, h; } GridParams;
typedef struct { uint32_t w, h, src_ch, lw, lh; } DeconSeedParams;
typedef struct { uint32_t in_w, in_h, out_w, out_h; } DeconStepParams;
typedef struct { uint32_t src_w, src_h, src_ch, qw, qh; } LumaParams;
typedef struct { uint32_t qw, qh, bw, bh; } MotionParams;
typedef struct { uint32_t src_w, src_h, src_ch, bw, bh, has_prev; } ComposeParams;
typedef struct {
    uint32_t src_w, src_h, src_ch;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h, write_rgba, write_alpha, bw, bh;
} WarpParams;
typedef struct { uint32_t src_w, src_h, src_ch, bw, bh; float cut; } SmoothParams;

// The three largest argument lists: buffers at 8 bytes each, then parameters.
_Static_assert(6 * 8 + sizeof(ApplyParams) <= RMBG_MAX_ARG_BYTES, "ApplyParams");
_Static_assert(8 * 8 + sizeof(CompositeRefineParams) <= RMBG_MAX_ARG_BYTES, "CompositeRefineParams");
_Static_assert(7 * 8 + sizeof(WarpParams) <= RMBG_MAX_ARG_BYTES, "WarpParams");

// State carried between video frames. `size` is that of the keyframe and the previous frame.
typedef struct {
    RmbgSize size;
    bool has_key, has_prev, has_field, has_smooth_prev;
    bool diff_ready;  // FIELD_CUR belongs to the frame about to be refined
    float smooth_cut;
} Temporal;

struct RmbgMetalEngine {
    RmbgGpu *gpu;
    void *map;
    size_t map_len, weights_len;
    FileHeader header;
    TensorDesc *tensors;
    OpDesc *ops;
    uint64_t arena_bytes;
    Temporal t;
    char last_err[512];
};

typedef struct RmbgMetalEngine Engine;

static uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
static uint32_t quarter(uint32_t v) { return v >= 4u ? v / 4u : 1u; }
static uint32_t blocks(uint32_t v) { return div_up(v, 16u); }
static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1u) & ~(a - 1u); }

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

#define FAIL(e, code, ...) return (set_err((e)->last_err, sizeof((e)->last_err), __VA_ARGS__), (code))

static int32_t copy_text(uint8_t *out, size_t cap, const char *text) {
    size_t n = strlen(text);
    if (n >= cap) n = cap - 1;
    memcpy(out, text, n);
    out[n] = 0;
    return (int32_t)n;
}

// ---- Model file ----

static uint32_t crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

// Points into the mapped file.
typedef struct {
    FileHeader header;
    const SlotDesc *slots;
    const TensorDesc *tensors;
    const OpDesc *ops;
} Manifest;

static bool op_is_valid(const OpDesc *op, const FileHeader *h) {
    int32_t slots = (int32_t)h->num_slots, tensors = (int32_t)h->tensor_count;
    bool two_inputs = op->op_type == OP_CONCAT || op->op_type == OP_ADD;
    if (op->op_type < OP_CONV2D || op->op_type > OP_SIGMOID) return false;
    if (op->in0_slot < 0 || op->in0_slot >= slots || op->out_slot < 0 || op->out_slot >= slots) return false;
    if (op->in1_slot >= slots || (two_inputs && op->in1_slot < 0)) return false;
    if (op->w_tensor >= tensors || op->b_tensor >= tensors) return false;
    return op->op_type != OP_CONV2D || (op->w_tensor >= 0 && op->b_tensor >= 0);
}

// Checks everything the passes later index with. NULL when the file is sound, else what is wrong.
static const char *read_manifest(const uint8_t *base, size_t len, Manifest *m) {
    if (len < 68) return "weights file too small";
    FileHeader *h = &m->header;
    memcpy(h, base, sizeof(*h));
    if (memcmp(h->magic, RMBG_MAGIC, 8) != 0 || h->version != RMBG_VERSION) return "bad .rmbg magic or version";
    if (crc32(base, 60) != h->header_crc32) return "bad header CRC32";
    if (len % RMBG_PAGE_SIZE != 0) return "weights file length is not a multiple of 16384";
    uint64_t tables_end = 64ull + h->num_slots * 16ull + h->tensor_count * 96ull + h->op_count * 64ull;
    if (tables_end + 4ull > len) return "truncated metadata tables";
    uint32_t tables_crc;
    memcpy(&tables_crc, base + tables_end, 4);
    if (crc32(base + 64, (size_t)(tables_end - 64)) != tables_crc) return "bad tables CRC32";
    uint64_t data_start = align_up(tables_end + 4ull, RMBG_PAGE_SIZE);
    if (data_start > len || h->op_count == 0 || h->num_slots == 0) return "invalid data_start or empty graph";
    if (h->num_slots > RMBG_MAX_BUFS - RMBG_BUF_SLOT0) return "too many activation slots";
    if (h->input_w == 0 || h->input_h == 0 || h->input_w > 16384u || h->input_h > 16384u) return "invalid model input size";

    m->slots = (const SlotDesc *)(base + 64);
    m->tensors = (const TensorDesc *)(m->slots + h->num_slots);
    m->ops = (const OpDesc *)(m->tensors + h->tensor_count);
    for (uint32_t i = 0; i < h->tensor_count; i++) {
        uint64_t off = m->tensors[i].offset, n = m->tensors[i].nbytes;
        if (off < data_start || off % RMBG_TENSOR_ALIGN != 0 || off > len || n > len - off) {
            return "tensor offset out of bounds or unaligned";
        }
    }
    for (uint32_t i = 0; i < h->op_count; i++) {
        if (!op_is_valid(&m->ops[i], h)) return "op refers to a missing slot or tensor";
    }
    return NULL;
}

static void *map_file(const uint8_t *path, size_t path_len, size_t *len, const char **why) {
    char *name = (char *)malloc(path_len + 1);
    *why = "out of memory";
    if (!name) return NULL;
    memcpy(name, path, path_len);
    name[path_len] = 0;
    int fd = open(name, O_RDONLY);
    free(name);
    *why = "failed to open weights file";
    if (fd < 0) return NULL;
    struct stat st;
    void *map = MAP_FAILED;
    *why = "weights file too small or unreadable";
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        *len = (size_t)st.st_size;
        *why = "mmap failed";
        map = mmap(NULL, *len, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);
    return map == MAP_FAILED ? NULL : map;
}

static void destroy(Engine *e) {
    if (e->gpu) rmbg_gpu_close(e->gpu);
    if (e->map) munmap(e->map, e->map_len);
    free(e->tensors);
    free(e->ops);
    free(e);
}

// Fills e->last_err and returns false on failure; the caller destroys the engine.
static bool open_model(Engine *e, const uint8_t *path, size_t path_len) {
    char *err = e->last_err;
    size_t cap = sizeof(e->last_err);
    const char *why;
    Manifest m;
    e->map = map_file(path, path_len, &e->map_len, &why);
    if (e->map) why = read_manifest((const uint8_t *)e->map, e->map_len, &m);
    if (!e->map || why) return set_err(err, cap, "%s", why), false;

    e->header = m.header;
    e->weights_len = e->map_len;
    size_t tensor_bytes = m.header.tensor_count * sizeof(TensorDesc), op_bytes = m.header.op_count * sizeof(OpDesc);
    e->tensors = (TensorDesc *)malloc(tensor_bytes + 1);
    e->ops = (OpDesc *)malloc(op_bytes);
    if (!e->tensors || !e->ops) return set_err(err, cap, "out of memory"), false;
    memcpy(e->tensors, m.tensors, tensor_bytes);
    memcpy(e->ops, m.ops, op_bytes);

    e->gpu = rmbg_gpu_open(err, cap);
    if (!e->gpu) return false;
    bool keeps_map = false;
    if (!rmbg_gpu_load_weights(e->gpu, e->map, e->map_len, &keeps_map, err, cap)) return false;
    for (uint32_t i = 0; i < e->header.num_slots; i++) {
        uint64_t bytes = align_up(m.slots[i].max_bytes, 64u);
        if (!rmbg_gpu_reserve(e->gpu, RMBG_BUF_SLOT0 + i, bytes, false)) {
            return set_err(err, cap, "out of GPU memory for the model"), false;
        }
        e->arena_bytes += bytes;
    }
    if (!rmbg_gpu_reserve(e->gpu, RMBG_BUF_MINMAX, 16, false) || !rmbg_gpu_reserve(e->gpu, RMBG_BUF_STATS, 16, true)) {
        return set_err(err, cap, "out of GPU memory"), false;
    }
    if (!keeps_map) {
        munmap(e->map, e->map_len);
        e->map = NULL;
    }
    return true;
}

// ---- Passes ----

#define BINDS(...) ((const RmbgBind[]){__VA_ARGS__}), (int)(sizeof((const RmbgBind[]){__VA_ARGS__}) / sizeof(RmbgBind))
#define B(buf) { (buf), 0 }
#define AT(buf, off) { (buf), (off) }
#define PARAMS(p) &(p), (uint32_t)sizeof(p)

uint64_t rmbg_refine_bytes(uint32_t prob_w, uint32_t prob_h) { return (uint64_t)prob_w * prob_h * 40u; }

void rmbg_record_matte(RmbgGpu *g, uint32_t prob_buf, uint32_t prob_w, uint32_t prob_h, RmbgSize src,
                       const RmbgBackdrop *bg, bool refine, bool stretch, float max_px_inv,
                       bool write_rgba, bool write_alpha) {
    CompositeRefineParams cp = {
        .base = {
            .prob_w = prob_w, .prob_h = prob_h, .dst_w = src.w, .dst_h = src.h, .src_ch = src.ch,
            .bg_mode = bg->mode, .bg_rgb = bg->rgb, .bg_w = bg->w, .bg_h = bg->h,
            .write_rgba = write_rgba, .write_alpha = write_alpha, .stretch = stretch,
        },
        .max_px_inv = max_px_inv,
    };
    if (!refine) {
        rmbg_gpu_run(g, RMBG_K_COMPOSITE,
                     BINDS(B(prob_buf), B(RMBG_BUF_MINMAX), B(RMBG_BUF_SRC), B(bg->buf), B(RMBG_BUF_OUT_RGBA), B(RMBG_BUF_OUT_ALPHA)),
                     PARAMS(cp.base), src.w, src.h, 1);
        return;
    }
    // RMBG_BUF_REFINE holds 16 + 8 + 16 bytes per probability pixel. The last step puts the
    // filtered coefficients back at the start, over the downscaled frame it no longer needs.
    uint64_t n = (uint64_t)prob_w * prob_h, q = n * 16u, ab = q + n * 8u;
    RefineDownParams dp = { prob_w, prob_h, src.w, src.h, src.ch, stretch, max_px_inv };
    GridParams gp = { prob_w, prob_h };
    rmbg_gpu_run(g, RMBG_K_REFINE_DOWN, BINDS(B(prob_buf), B(RMBG_BUF_MINMAX), B(RMBG_BUF_SRC), B(RMBG_BUF_REFINE)),
                 PARAMS(dp), prob_w, prob_h, 1);
    rmbg_gpu_run(g, RMBG_K_REFINE_COLOR, BINDS(B(RMBG_BUF_REFINE), AT(RMBG_BUF_REFINE, q)), PARAMS(gp), prob_w, prob_h, 1);
    rmbg_gpu_run(g, RMBG_K_REFINE_FIT, BINDS(B(RMBG_BUF_REFINE), AT(RMBG_BUF_REFINE, q), AT(RMBG_BUF_REFINE, ab)),
                 PARAMS(gp), prob_w, prob_h, 1);
    rmbg_gpu_run(g, RMBG_K_REFINE_MEAN, BINDS(AT(RMBG_BUF_REFINE, ab), B(RMBG_BUF_REFINE)), PARAMS(gp), prob_w, prob_h, 1);
    rmbg_gpu_run(g, RMBG_K_COMPOSITE_REFINE,
                 BINDS(B(prob_buf), B(RMBG_BUF_MINMAX), B(RMBG_BUF_SRC), B(bg->buf), B(RMBG_BUF_OUT_RGBA), B(RMBG_BUF_OUT_ALPHA),
                       B(RMBG_BUF_REFINE), AT(RMBG_BUF_REFINE, q)),
                 PARAMS(cp), src.w, src.h, 1);
}

RmbgDeconLevels rmbg_decon_levels(uint32_t src_w, uint32_t src_h) {
    RmbgDeconLevels l = {0};
    uint32_t w = div_up(src_w, 4u), h = div_up(src_h, 4u);
    for (;;) {
        l.w[l.count] = w;
        l.h[l.count] = h;
        l.off[l.count++] = l.bytes;
        l.bytes += (uint64_t)w * h * 32u;
        if ((w == 1u && h == 1u) || l.count == RMBG_DECON_MAX_LEVELS) return l;
        w = div_up(w, 2u);
        h = div_up(h, 2u);
    }
}

// Leaves the filled finest level at RMBG_BUF_DECON offset 0.
static void record_decontaminate(RmbgGpu *g, const RmbgDeconLevels *l, RmbgSize src) {
    DeconSeedParams sp = { src.w, src.h, src.ch, l->w[0], l->h[0] };
    rmbg_gpu_run(g, RMBG_K_DECON_SEED, BINDS(B(RMBG_BUF_OUT_ALPHA), B(RMBG_BUF_SRC), B(RMBG_BUF_DECON)),
                 PARAMS(sp), l->w[0], l->h[0], 1);
    for (int i = 1; i < l->count; i++) {
        DeconStepParams p = { l->w[i - 1], l->h[i - 1], l->w[i], l->h[i] };
        rmbg_gpu_run(g, RMBG_K_DECON_REDUCE, BINDS(AT(RMBG_BUF_DECON, l->off[i - 1]), AT(RMBG_BUF_DECON, l->off[i])),
                     PARAMS(p), l->w[i], l->h[i], 1);
    }
    for (int i = l->count - 2; i >= 0; i--) {
        DeconStepParams p = { l->w[i + 1], l->h[i + 1], l->w[i], l->h[i] };
        rmbg_gpu_run(g, RMBG_K_DECON_FILL, BINDS(AT(RMBG_BUF_DECON, l->off[i + 1]), AT(RMBG_BUF_DECON, l->off[i])),
                     PARAMS(p), l->w[i], l->h[i], 1);
    }
}

void rmbg_record_finish(RmbgGpu *g, RmbgSize src, const RmbgBackdrop *bg, const RmbgDeconLevels *decon,
                        uint32_t feather, bool write_rgba) {
    if (decon) record_decontaminate(g, decon, src);
    if (feather > 0u) {
        FeatherParams fp = { src.w, src.h, feather };
        rmbg_gpu_run(g, RMBG_K_FEATHER_H, BINDS(B(RMBG_BUF_OUT_ALPHA), B(RMBG_BUF_TMP_ALPHA)), PARAMS(fp), src.w, src.h, 1);
        rmbg_gpu_run(g, RMBG_K_FEATHER_V, BINDS(B(RMBG_BUF_TMP_ALPHA), B(RMBG_BUF_OUT_ALPHA)), PARAMS(fp), src.w, src.h, 1);
    }
    if (!write_rgba) return;

    ApplyParams ap = {
        .base = {
            .dst_w = src.w, .dst_h = src.h, .src_ch = src.ch,
            .bg_mode = bg->mode, .bg_rgb = bg->rgb, .bg_w = bg->w, .bg_h = bg->h,
            .write_rgba = 1u, .stretch = decon != NULL,
        },
    };
    // Without decontamination the two levels are not read, but something has to be bound.
    RmbgBind level = B(RMBG_BUF_MINMAX), near = B(RMBG_BUF_MINMAX);
    if (decon) {
        // The level whose texels are about 1/24 of the long side. Its weights say how much
        // near-solid foreground is around.
        uint32_t long_side = src.w > src.h ? src.w : src.h;
        int n = 0;
        while (n + 1 < decon->count && (8ull << n) * 24u <= long_side) n++;
        level = (RmbgBind)B(RMBG_BUF_DECON);
        near = (RmbgBind)AT(RMBG_BUF_DECON, decon->off[n]);
        ap.lw = decon->w[0];
        ap.lh = decon->h[0];
        ap.nw = decon->w[n];
        ap.nh = decon->h[n];
        ap.near_px = 4u << n;
    }
    rmbg_gpu_run(g, RMBG_K_APPLY_COMPOSITE,
                 BINDS(B(RMBG_BUF_OUT_ALPHA), B(RMBG_BUF_SRC), B(bg->buf), B(RMBG_BUF_OUT_RGBA), level, near),
                 PARAMS(ap), src.w, src.h, 1);
}

static void record_network(Engine *e, RmbgSize src, float max_px_inv) {
    RmbgGpu *g = e->gpu;
    const FileHeader *h = &e->header;
    PreprocessParams pp = {
        .src_w = src.w, .src_h = src.h, .src_ch = src.ch, .dst_w = h->input_w, .dst_h = h->input_h,
        .mean = { h->norm_mean[0], h->norm_mean[1], h->norm_mean[2] },
        .std = { h->norm_std[0], h->norm_std[1], h->norm_std[2] },
        .max_px_inv = max_px_inv,
    };
    rmbg_gpu_run(g, RMBG_K_LANCZOS_H, BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_LANCZOS_TMP)), PARAMS(pp), pp.dst_w, src.h, 1);
    rmbg_gpu_run(g, RMBG_K_LANCZOS_V, BINDS(B(RMBG_BUF_LANCZOS_TMP), B(RMBG_BUF_SLOT0)), PARAMS(pp), pp.dst_w, pp.dst_h, 1);

    for (uint32_t i = 0; i < h->op_count; i++) {
        const OpDesc *op = &e->ops[i];
        uint32_t in0 = RMBG_BUF_SLOT0 + (uint32_t)op->in0_slot, out = RMBG_BUF_SLOT0 + (uint32_t)op->out_slot;
        uint32_t in1 = op->in1_slot >= 0 ? RMBG_BUF_SLOT0 + (uint32_t)op->in1_slot : in0;
        uint32_t w = op->w_out, h_out = op->h_out, area = w * h_out;
        ElemParams ep = { op->h_in, op->w_in, op->c_in, op->h_out, op->w_out, 0, op->flags };
        switch (op->op_type) {
        case OP_CONV2D: {
            const TensorDesc *wt = &e->tensors[op->w_tensor], *bt = &e->tensors[op->b_tensor];
            bool in_4ch = (op->flags & FLAG_CONV_IN_4CH) != 0, out_1ch = (op->flags & FLAG_CONV_OUT_1CH) != 0;
            ConvParams cp = {
                .h_in = op->h_in, .w_in = op->w_in, .c_in = op->c_in,
                .h_out = op->h_out, .w_out = op->w_out, .c_out = op->c_out,
                .kh = op->kh, .kw = op->kw, .sh = op->sh, .sw = op->sw,
                .ph = op->ph, .pw = op->pw, .dh = op->dh, .dw = op->dw,
                .n_pad = in_4ch || out_1ch ? op->c_out : wt->dims[1],
                .fuse_relu = (op->flags & FLAG_FUSE_RELU) ? 1u : 0u,
            };
            bool plain_3x3 = op->kh == 3 && op->kw == 3 && op->sh == 1 && op->sw == 1 &&
                             op->dh == 1 && op->dw == 1 && op->ph == 1 && op->pw == 1;
            RmbgKernel k = RMBG_K_CONV_TILED;
            uint32_t x = op->c_out, y = area, z = 1;
            if (in_4ch) {
                k = RMBG_K_CONV_IN; x = op->c_out >> 2; y = w; z = h_out;
            } else if (out_1ch) {
                k = RMBG_K_CONV_OUT1; x = w; y = h_out;
            } else if (plain_3x3 && (op->c_out & 63u) == 0u && (op->c_in & 15u) == 0u) {
                k = RMBG_K_CONV_HALO_N64; y = w; z = h_out;
            }
            rmbg_gpu_run(g, k, BINDS(B(in0), AT(RMBG_BUF_WEIGHTS, wt->offset), AT(RMBG_BUF_WEIGHTS, bt->offset), B(out)),
                         PARAMS(cp), x, y, z);
            break;
        }
        case OP_MAXPOOL2D:
            rmbg_gpu_run(g, RMBG_K_MAXPOOL, BINDS(B(in0), B(out)), PARAMS(ep), op->c_in >> 2, w, h_out);
            break;
        case OP_UPSAMPLE_BILINEAR: {
            bool by4 = (op->c_in & 3u) == 0u;
            rmbg_gpu_run(g, by4 ? RMBG_K_UPSAMPLE_V4 : RMBG_K_UPSAMPLE_S, BINDS(B(in0), B(out)), PARAMS(ep),
                         by4 ? op->c_in >> 2 : op->c_in, w, h_out);
            break;
        }
        case OP_CONCAT:
            ep.c_in1 = op->in1_c;
            rmbg_gpu_run(g, RMBG_K_CONCAT, BINDS(B(in0), B(in1), B(out)), PARAMS(ep), op->c_out >> 2, area, 1);
            break;
        case OP_ADD:
            rmbg_gpu_run(g, RMBG_K_ADD, BINDS(B(in0), B(in1), B(out)), PARAMS(ep), (area * op->c_in) >> 2, 1, 1);
            break;
        case OP_SIGMOID: {
            uint32_t count = area * op->c_out;
            rmbg_gpu_run(g, RMBG_K_RESET_MM, BINDS(B(RMBG_BUF_MINMAX)), NULL, 0, 1, 1, 1);
            rmbg_gpu_run(g, RMBG_K_SIGMOID_MM, BINDS(B(in0), B(out), B(RMBG_BUF_MINMAX)), PARAMS(count), count, 1, 1);
            break;
        }
        }
    }
}

// ---- Video state ----

// Drops the keyframe and the previous frame; the next frame must be a keyframe.
static void temporal_forget(Temporal *t) {
    t->has_key = t->has_prev = t->has_field = t->has_smooth_prev = t->diff_ready = false;
}

static bool same_size(RmbgSize a, RmbgSize b) { return a.w == b.w && a.h == b.h && a.ch == b.ch; }

static uint64_t luma_bytes(RmbgSize s) { return (uint64_t)quarter(s.w) * quarter(s.h) * 4u; }
static uint64_t field_bytes(RmbgSize s) { return (uint64_t)blocks(s.w) * blocks(s.h) * 16u; }

static bool temporal_reserve(Engine *e, RmbgSize s) {
    if (!same_size(e->t.size, s)) {
        temporal_forget(&e->t);
        e->t.size = s;
    }
    uint64_t pix = (uint64_t)s.w * s.h, field = field_bytes(s), luma = luma_bytes(s);
    RmbgGpu *g = e->gpu;
    if (!rmbg_gpu_reserve(g, RMBG_BUF_LUMA_CUR, luma, false) || !rmbg_gpu_reserve(g, RMBG_BUF_LUMA_PREV, luma, false) ||
        !rmbg_gpu_reserve(g, RMBG_BUF_MOTION, field, false) || !rmbg_gpu_reserve(g, RMBG_BUF_FIELD_CUR, field, false) ||
        !rmbg_gpu_reserve(g, RMBG_BUF_FIELD_PREV, field, false)) {
        return false;
    }
    return e->t.smooth_cut <= 0.0f || (rmbg_gpu_reserve(g, RMBG_BUF_PREV_SRC, pix * s.ch, false) &&
                                       rmbg_gpu_reserve(g, RMBG_BUF_PREV_ALPHA, pix, false));
}

// Quarter-size luma of the frame, then its motion against the previous frame if there is one.
static void record_motion(Engine *e) {
    RmbgSize s = e->t.size;
    uint32_t qw = quarter(s.w), qh = quarter(s.h), bw = blocks(s.w), bh = blocks(s.h);
    LumaParams lp = { s.w, s.h, s.ch, qw, qh };
    rmbg_gpu_run(e->gpu, RMBG_K_LUMA, BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_LUMA_CUR)), PARAMS(lp), qw, qh, 1);
    if (!e->t.has_prev) return;
    MotionParams mp = { qw, qh, bw, bh };
    rmbg_gpu_run(e->gpu, RMBG_K_MOTION, BINDS(B(RMBG_BUF_LUMA_CUR), B(RMBG_BUF_LUMA_PREV), B(RMBG_BUF_MOTION)),
                 PARAMS(mp), bw, bh, 1);
}

static void record_stats(Engine *e, uint32_t field) {
    uint32_t count = blocks(e->t.size.w) * blocks(e->t.size.h);
    rmbg_gpu_run(e->gpu, RMBG_K_STATS, BINDS(B(field), B(RMBG_BUF_STATS)), PARAMS(count), 1, 1, 1);
}

// Ends the temporal part of a frame: smooths the alpha against the previous frame, then makes
// this frame the previous one. Needs record_motion earlier in the frame, or in the video_diff
// just before it. Must come before feathering, or reused frames would be feathered twice.
static void record_advance(Engine *e, bool keyframe, bool warped) {
    Temporal *t = &e->t;
    RmbgSize s = t->size;
    RmbgGpu *g = e->gpu;
    uint64_t pix = (uint64_t)s.w * s.h;
    if (t->smooth_cut > 0.0f && t->has_smooth_prev) {
        record_stats(e, RMBG_BUF_MOTION);
        SmoothParams sp = { s.w, s.h, s.ch, blocks(s.w), blocks(s.h), t->smooth_cut };
        rmbg_gpu_run(g, RMBG_K_SMOOTH,
                     BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_PREV_SRC), B(RMBG_BUF_PREV_ALPHA), B(RMBG_BUF_OUT_ALPHA),
                           B(RMBG_BUF_MOTION), B(RMBG_BUF_STATS)),
                     PARAMS(sp), s.w, s.h, 1);
    }
    rmbg_gpu_copy(g, RMBG_BUF_LUMA_CUR, RMBG_BUF_LUMA_PREV, luma_bytes(s));
    t->has_prev = true;
    if (keyframe) {
        rmbg_gpu_copy(g, RMBG_BUF_SRC, RMBG_BUF_KEY_SRC, pix * s.ch);
        rmbg_gpu_copy(g, RMBG_BUF_OUT_ALPHA, RMBG_BUF_KEY_ALPHA, pix);
        t->has_key = true;
        t->has_field = false;
    }
    if (warped) {
        rmbg_gpu_copy(g, RMBG_BUF_FIELD_CUR, RMBG_BUF_FIELD_PREV, field_bytes(s));
        t->has_field = true;
    }
    if (t->smooth_cut > 0.0f) {
        rmbg_gpu_copy(g, RMBG_BUF_SRC, RMBG_BUF_PREV_SRC, pix * s.ch);
        rmbg_gpu_copy(g, RMBG_BUF_OUT_ALPHA, RMBG_BUF_PREV_ALPHA, pix);
        t->has_smooth_prev = true;
    }
    t->diff_ready = false;
}

// ---- One frame ----

typedef struct {
    const uint8_t *src;
    RmbgSize size;
    uint64_t src_bytes, pix;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h;
    const uint8_t *bg;
    uint64_t bg_bytes;
    uint32_t feather;
    uint8_t *out_rgba, *out_alpha;
    bool supplied, refine, decon;
    // The alpha changes after the first composite, so the colours are composited at the end.
    bool late_rgba;
    RmbgDeconLevels levels;
} Frame;

// Fills `f` from the public arguments. The shaders index with 32 bits, sample the background
// without a size check, and loop over the feather radius, so all of that is refused here.
static int32_t frame_init(Engine *e, Frame *f, const uint8_t *src, uint32_t w, uint32_t h, uint32_t ch,
                          uint32_t bg_mode, uint32_t bg_rgb, const uint8_t *bg, uint32_t bg_w, uint32_t bg_h,
                          uint32_t feather, uint32_t effects, uint8_t *out_rgba, uint64_t rgba_cap,
                          uint8_t *out_alpha, uint64_t alpha_cap) {
    if (!src || w == 0 || h == 0 || (ch != 3 && ch != 4)) FAIL(e, ERR_ARGS, "bad frame: %ux%u, %u channels", w, h, ch);
    uint64_t pix = (uint64_t)w * h;
    if (pix > UINT32_MAX / 4u || (uint64_t)h * e->header.input_w > UINT32_MAX) FAIL(e, ERR_ARGS, "frame of %ux%u is too large", w, h);
    if (rgba_cap == 0) out_rgba = NULL;
    if (alpha_cap == 0) out_alpha = NULL;
    if (out_rgba && rgba_cap < pix * 4u) FAIL(e, ERR_RGBA_CAP, "RGBA output buffer is too small");
    if (out_alpha && alpha_cap < pix) FAIL(e, ERR_ALPHA_CAP, "alpha output buffer is too small");
    if (feather > 4096u) FAIL(e, ERR_ARGS, "feather radius %u is too large", feather);
    if (bg_mode > RMBG_BG_BLUR_SOURCE) FAIL(e, ERR_ARGS, "unknown background mode %u", bg_mode);
    bool image = bg_mode == RMBG_BG_IMAGE_RGBA && out_rgba;
    if (image && (!bg || bg_w == 0u || bg_h == 0u || (uint64_t)bg_w * bg_h > UINT32_MAX / 4u)) {
        FAIL(e, ERR_ARGS, "bad background image: %ux%u", bg_w, bg_h);
    }
    *f = (Frame){
        .src = src, .size = { w, h, ch }, .src_bytes = pix * ch, .pix = pix,
        .bg_mode = bg_mode, .bg_rgb = bg_rgb, .bg_w = bg_w, .bg_h = bg_h,
        .bg = image ? bg : NULL, .bg_bytes = image ? (uint64_t)bg_w * bg_h * 4u : 0u,
        .feather = feather, .out_rgba = out_rgba, .out_alpha = out_alpha,
        .supplied = (effects & RMBG_EFFECT_SUPPLIED_MASK) != 0u,
        .decon = (effects & RMBG_EFFECT_DECONTAMINATE) != 0u && out_rgba,
    };
    f->refine = !f->supplied && (effects & RMBG_EFFECT_REFINE_EDGES) != 0u;
    f->late_rgba = feather > 0u || f->decon || f->supplied || e->t.smooth_cut > 0.0f;
    if (f->decon) f->levels = rmbg_decon_levels(w, h);
    return 0;
}

// True when something reads the alpha: the caller, the late composite, or the next frame.
static bool frame_reserve(Engine *e, const Frame *f, bool alpha) {
    RmbgGpu *g = e->gpu;
    uint64_t rgba = f->pix * 4u;
    bool blur = f->bg_mode == RMBG_BG_BLUR_SOURCE && f->out_rgba;
    return rmbg_gpu_reserve(g, RMBG_BUF_SRC, f->src_bytes, true) &&
           rmbg_gpu_reserve(g, RMBG_BUF_BG, f->bg_bytes, true) &&
           rmbg_gpu_reserve(g, RMBG_BUF_OUT_RGBA, f->out_rgba ? rgba : 0u, true) &&
           rmbg_gpu_reserve(g, RMBG_BUF_OUT_ALPHA, alpha ? f->pix : 0u, f->out_alpha != NULL) &&
           (f->feather == 0u || rmbg_gpu_reserve(g, RMBG_BUF_TMP_ALPHA, f->pix, false)) &&
           (!f->decon || rmbg_gpu_reserve(g, RMBG_BUF_DECON, f->levels.bytes, false)) &&
           (!blur || (rmbg_gpu_reserve(g, RMBG_BUF_BLUR_TMP, rgba, false) && rmbg_gpu_reserve(g, RMBG_BUF_BLUR_DST, rgba, false)));
}

// Starts the frame: uploads, and the background. A blurred background becomes an image here.
static bool frame_begin(Engine *e, const Frame *f, RmbgBackdrop *bg) {
    RmbgGpu *g = e->gpu;
    if (!rmbg_gpu_begin(g)) return false;
    rmbg_gpu_upload(g, RMBG_BUF_SRC, f->src, f->src_bytes);
    if (f->bg) rmbg_gpu_upload(g, RMBG_BUF_BG, f->bg, f->bg_bytes);
    if (f->supplied) rmbg_gpu_upload(g, RMBG_BUF_OUT_ALPHA, f->out_alpha, f->pix);
    *bg = (RmbgBackdrop){ RMBG_BUF_BG, f->bg_mode, f->bg_rgb, f->bg_w, f->bg_h };
    if (f->bg_mode == RMBG_BG_BLUR_SOURCE && f->out_rgba) {
        uint32_t w = f->size.w, h = f->size.h;
        uint32_t radius = f->bg_rgb < 1u ? 1u : f->bg_rgb > 64u ? 64u : f->bg_rgb;
        BlurParams bp = { w, h, f->size.ch, radius };
        rmbg_gpu_run(g, RMBG_K_BLUR_H, BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_BLUR_TMP)), PARAMS(bp), w, h, 1);
        rmbg_gpu_run(g, RMBG_K_BLUR_V, BINDS(B(RMBG_BUF_BLUR_TMP), B(RMBG_BUF_BLUR_DST)), PARAMS(bp), w, h, 1);
        *bg = (RmbgBackdrop){ RMBG_BUF_BLUR_DST, RMBG_BG_IMAGE_RGBA, f->bg_rgb, w, h };
    }
    return true;
}

static int32_t frame_finish(Engine *e, const Frame *f, const RmbgBackdrop *bg, float *out_gpu_ms) {
    if (f->late_rgba) {
        rmbg_record_finish(e->gpu, f->size, bg, f->decon ? &f->levels : NULL, f->feather, f->out_rgba != NULL);
    }
    RmbgRead reads[2];
    int n = 0;
    if (f->out_rgba) reads[n++] = (RmbgRead){ RMBG_BUF_OUT_RGBA, f->out_rgba, f->pix * 4u };
    if (f->out_alpha) reads[n++] = (RmbgRead){ RMBG_BUF_OUT_ALPHA, f->out_alpha, f->pix };
    if (!rmbg_gpu_finish(e->gpu, reads, n, out_gpu_ms, e->last_err, sizeof(e->last_err))) {
        temporal_forget(&e->t);
        return ERR_GPU;
    }
    return 0;
}

// 1 / the brightest colour value. A block at a time, so that the inner loop has no exit and the
// compiler can use vector instructions: a photo without pure white is scanned to its end.
static float max_pixel_inverse(const uint8_t *src, uint64_t bytes, uint32_t ch) {
    static const uint8_t COLOUR[4] = { 255, 255, 255, 0 };
    uint8_t top = 0;
    uint64_t i = 0;
    for (; bytes - i >= 4096u && top != 255; i += 4096u) {
        for (uint32_t k = 0; k < 4096u; k++) {
            uint8_t v = ch == 4 ? src[i + k] & COLOUR[k & 3u] : src[i + k];
            top = v > top ? v : top;
        }
    }
    for (; i < bytes && top != 255; i++) {
        if ((ch != 4 || (i & 3u) != 3u) && src[i] > top) top = src[i];
    }
    return top > 0 ? 1.0f / (float)top : 0.0f;
}

// ---- Public interface ----

static Engine *engine_of(uint64_t handle) {
    Engine *e = (Engine *)(uintptr_t)handle;
    if (e) e->last_err[0] = 0;
    return e;
}

int32_t rmbg_metal_infer(
    uint64_t handle, const uint8_t *src_pixels, uint32_t src_w, uint32_t src_h, uint32_t src_ch,
    uint32_t bg_mode, uint32_t bg_rgb_packed, const uint8_t *bg_rgba, uint32_t bg_w, uint32_t bg_h,
    uint32_t feather_radius, uint32_t effect_flags, uint32_t save_as_keyframe,
    uint8_t *out_rgba, uint64_t out_rgba_cap, uint8_t *out_alpha, uint64_t out_alpha_cap, float *out_gpu_ms
) {
    Engine *e = engine_of(handle);
    if (!e) return ERR_ARGS;
    Frame f;
    int32_t rc = frame_init(e, &f, src_pixels, src_w, src_h, src_ch, bg_mode, bg_rgb_packed, bg_rgba, bg_w, bg_h,
                            feather_radius, effect_flags, out_rgba, out_rgba_cap, out_alpha, out_alpha_cap);
    if (rc != 0) return rc;
    bool keyframe = save_as_keyframe != 0u;
    if (f.supplied && !f.out_alpha) FAIL(e, ERR_NO_MATTE, "no matte was supplied");
    if (f.supplied && keyframe) FAIL(e, ERR_ARGS, "a supplied matte cannot be a keyframe");
    bool temporal = !f.supplied && (keyframe || e->t.smooth_cut > 0.0f);
    bool alpha = f.out_alpha || f.late_rgba || temporal;

    RmbgGpu *g = e->gpu;
    const FileHeader *h = &e->header;
    if (keyframe) e->t.has_key = false;
    if (!frame_reserve(e, &f, alpha) ||
        (!f.supplied && !rmbg_gpu_reserve(g, RMBG_BUF_LANCZOS_TMP, (uint64_t)src_h * h->input_w * 8u, false)) ||
        (f.refine && !rmbg_gpu_reserve(g, RMBG_BUF_REFINE, rmbg_refine_bytes(h->input_w, h->input_h), false)) ||
        (keyframe && (!rmbg_gpu_reserve(g, RMBG_BUF_KEY_SRC, f.src_bytes, false) ||
                      !rmbg_gpu_reserve(g, RMBG_BUF_KEY_ALPHA, f.pix, false))) ||
        (temporal && !temporal_reserve(e, f.size))) {
        FAIL(e, ERR_MEMORY, "out of GPU memory for %ux%u", src_w, src_h);
    }

    RmbgBackdrop bg;
    if (!frame_begin(e, &f, &bg)) FAIL(e, ERR_GPU, "cannot start a GPU frame");
    if (!f.supplied) {
        float max_px_inv = max_pixel_inverse(src_pixels, f.src_bytes, src_ch);
        uint32_t prob = RMBG_BUF_SLOT0 + (uint32_t)e->ops[h->op_count - 1].out_slot;
        record_network(e, f.size, max_px_inv);
        rmbg_record_matte(g, prob, h->input_w, h->input_h, f.size, &bg, f.refine, true, max_px_inv,
                          f.out_rgba && !f.late_rgba, alpha);
    }
    if (temporal) {
        record_motion(e);
        record_advance(e, keyframe, false);
    }
    return frame_finish(e, &f, &bg, out_gpu_ms);
}

int32_t rmbg_metal_video_set_smooth(uint64_t handle, float cut_thresh) {
    Engine *e = engine_of(handle);
    if (!e) return ERR_ARGS;
    e->t.smooth_cut = cut_thresh;
    temporal_forget(&e->t);
    return 0;
}

int32_t rmbg_metal_video_diff(
    uint64_t handle, const uint8_t *src_pixels, uint32_t src_w, uint32_t src_h, uint32_t src_ch,
    float *out_stats4, float *out_gpu_ms
) {
    Engine *e = engine_of(handle);
    if (!e) return ERR_ARGS;
    if (!src_pixels || !out_stats4) FAIL(e, ERR_ARGS, "null argument");
    RmbgSize s = { src_w, src_h, src_ch };
    if (!e->t.has_key || !same_size(e->t.size, s)) FAIL(e, ERR_NO_KEYFRAME, "no keyframe of %ux%u", src_w, src_h);
    RmbgGpu *g = e->gpu;
    uint64_t src_bytes = (uint64_t)src_w * src_h * src_ch;
    if (!rmbg_gpu_reserve(g, RMBG_BUF_SRC, src_bytes, true) || !temporal_reserve(e, s)) {
        FAIL(e, ERR_MEMORY, "out of GPU memory for %ux%u", src_w, src_h);
    }
    if (!rmbg_gpu_begin(g)) FAIL(e, ERR_GPU, "cannot start a GPU frame");
    rmbg_gpu_upload(g, RMBG_BUF_SRC, src_pixels, src_bytes);
    record_motion(e);
    ComposeParams cp = { src_w, src_h, src_ch, blocks(src_w), blocks(src_h), e->t.has_field };
    rmbg_gpu_run(g, RMBG_K_COMPOSE,
                 BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_KEY_SRC), B(RMBG_BUF_KEY_ALPHA), B(RMBG_BUF_MOTION),
                       B(RMBG_BUF_FIELD_PREV), B(RMBG_BUF_FIELD_CUR)),
                 PARAMS(cp), cp.bw, cp.bh, 1);
    record_stats(e, RMBG_BUF_FIELD_CUR);
    RmbgRead read = { RMBG_BUF_STATS, out_stats4, 4u * sizeof(float) };
    if (!rmbg_gpu_finish(g, &read, 1, out_gpu_ms, e->last_err, sizeof(e->last_err))) {
        temporal_forget(&e->t);
        return ERR_GPU;
    }
    e->t.diff_ready = true;
    return 0;
}

int32_t rmbg_metal_video_delta_refine(
    uint64_t handle, const uint8_t *src_pixels, uint32_t src_w, uint32_t src_h, uint32_t src_ch,
    uint32_t bg_mode, uint32_t bg_rgb_packed, const uint8_t *bg_rgba, uint32_t bg_w, uint32_t bg_h,
    uint32_t feather_radius, uint32_t effect_flags,
    uint8_t *out_rgba, uint64_t out_rgba_cap, uint8_t *out_alpha, uint64_t out_alpha_cap, float *out_gpu_ms
) {
    Engine *e = engine_of(handle);
    if (!e) return ERR_ARGS;
    Frame f;
    int32_t rc = frame_init(e, &f, src_pixels, src_w, src_h, src_ch, bg_mode, bg_rgb_packed, bg_rgba, bg_w, bg_h,
                            feather_radius, effect_flags & ~RMBG_EFFECT_SUPPLIED_MASK,
                            out_rgba, out_rgba_cap, out_alpha, out_alpha_cap);
    if (rc != 0) return rc;
    if (!e->t.has_key || !same_size(e->t.size, f.size)) FAIL(e, ERR_NO_KEYFRAME, "no keyframe of %ux%u", src_w, src_h);
    if (!e->t.diff_ready) FAIL(e, ERR_NO_KEYFRAME, "delta_refine needs a video_diff of the same frame first");
    bool alpha = f.out_alpha || f.late_rgba;
    if (!frame_reserve(e, &f, alpha) || !temporal_reserve(e, f.size)) {
        FAIL(e, ERR_MEMORY, "out of GPU memory for %ux%u", src_w, src_h);
    }

    RmbgBackdrop bg;
    if (!frame_begin(e, &f, &bg)) FAIL(e, ERR_GPU, "cannot start a GPU frame");
    WarpParams wp = {
        .src_w = src_w, .src_h = src_h, .src_ch = src_ch,
        .bg_mode = bg.mode, .bg_rgb = bg.rgb, .bg_w = bg.w, .bg_h = bg.h,
        .write_rgba = f.out_rgba && !f.late_rgba, .write_alpha = alpha,
        .bw = blocks(src_w), .bh = blocks(src_h),
    };
    rmbg_gpu_run(e->gpu, RMBG_K_WARP,
                 BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_KEY_SRC), B(RMBG_BUF_KEY_ALPHA), B(bg.buf),
                       B(RMBG_BUF_OUT_RGBA), B(RMBG_BUF_OUT_ALPHA), B(RMBG_BUF_FIELD_CUR)),
                 PARAMS(wp), src_w, src_h, 1);
    record_advance(e, false, true);
    return frame_finish(e, &f, &bg, out_gpu_ms);
}

int32_t rmbg_metal_open(const uint8_t *weights_path_utf8, size_t path_len, uint64_t *out_handle, uint8_t *err_buf, size_t err_cap) {
    if (!weights_path_utf8 || !out_handle) {
        set_err((char *)err_buf, err_cap, "null argument");
        return ERR_ARGS;
    }
    *out_handle = 0;
    Engine *e = (Engine *)calloc(1, sizeof(*e));
    if (!e) {
        set_err((char *)err_buf, err_cap, "out of memory");
        return ERR_MEMORY;
    }
    if (!open_model(e, weights_path_utf8, path_len)) {
        set_err((char *)err_buf, err_cap, "%s", e->last_err);
        destroy(e);
        return ERR_GPU;
    }
    *out_handle = (uint64_t)(uintptr_t)e;
    return 0;
}

void rmbg_metal_close(uint64_t handle) {
    if (handle) destroy((Engine *)(uintptr_t)handle);
}

int32_t rmbg_metal_device_name(uint64_t handle, uint8_t *out_buf, size_t out_cap) {
    if (!handle || !out_buf || out_cap == 0) return ERR_ARGS;
    return copy_text(out_buf, out_cap, rmbg_gpu_name(((Engine *)(uintptr_t)handle)->gpu));
}

int32_t rmbg_metal_info(uint64_t handle, uint32_t *out_meta5, uint64_t *out_bytes2) {
    if (!handle) return ERR_ARGS;
    const Engine *e = (const Engine *)(uintptr_t)handle;
    if (out_meta5) {
        const FileHeader *h = &e->header;
        const uint32_t meta[5] = { h->input_w, h->input_h, h->op_count, h->tensor_count, h->num_slots };
        memcpy(out_meta5, meta, sizeof(meta));
    }
    if (out_bytes2) {
        out_bytes2[0] = e->weights_len;
        out_bytes2[1] = e->arena_bytes;
    }
    return 0;
}

int32_t rmbg_metal_last_error(uint64_t handle, uint8_t *out_buf, size_t out_cap) {
    if (!handle || !out_buf || out_cap == 0) return 0;
    return copy_text(out_buf, out_cap, ((const Engine *)(uintptr_t)handle)->last_err);
}

// Opens the device, builds every kernel, and adds 1.5 and 2.25 in half precision.
int32_t rmbg_metal_smoke_test(uint8_t *out_buf, size_t out_cap, float *out_sum) {
    char err[256];
    RmbgGpu *g = rmbg_gpu_open(err, sizeof(err));
    if (!g) return ERR_GPU;
    if (out_buf && out_cap > 0) copy_text(out_buf, out_cap, rmbg_gpu_name(g));
    const uint16_t a = 0x3E00u, b = 0x4080u;
    uint16_t sum = 0;
    bool ok = rmbg_gpu_reserve(g, RMBG_BUF_SRC, 2, true) && rmbg_gpu_reserve(g, RMBG_BUF_BG, 2, true) &&
              rmbg_gpu_reserve(g, RMBG_BUF_OUT_RGBA, 2, true) && rmbg_gpu_begin(g);
    if (ok) {
        uint32_t count = 1;
        RmbgRead read = { RMBG_BUF_OUT_RGBA, &sum, 2 };
        rmbg_gpu_upload(g, RMBG_BUF_SRC, &a, 2);
        rmbg_gpu_upload(g, RMBG_BUF_BG, &b, 2);
        rmbg_gpu_run(g, RMBG_K_FP16_ADD_ONE, BINDS(B(RMBG_BUF_SRC), B(RMBG_BUF_BG), B(RMBG_BUF_OUT_RGBA)), PARAMS(count), 1, 1, 1);
        ok = rmbg_gpu_finish(g, &read, 1, NULL, err, sizeof(err));
    }
    rmbg_gpu_close(g);
    // Exact for the normal, positive values this kernel can produce here.
    uint32_t bits = ((uint32_t)(sum & 0x7C00u) + (112u << 10)) << 13 | (uint32_t)(sum & 0x3FFu) << 13;
    if (ok && out_sum) memcpy(out_sum, &bits, 4);
    return ok ? 0 : ERR_GPU;
}

uint64_t rmbg_metal_peak_rss_bytes(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0;
#ifdef __APPLE__
    return (uint64_t)ru.ru_maxrss;
#else
    return (uint64_t)ru.ru_maxrss * 1024ull;
#endif
}
