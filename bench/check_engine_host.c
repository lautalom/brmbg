// Checks engine_core.c against a fake GPU that records what it is told: the model file checks,
// the frame state for video, and the order of the passes. Needs no GPU and no weights.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "engine_backend.h"
#include "metal_engine.h"

// ---- The fake adapter ----

struct RmbgGpu { bool in_frame; };

static char tape[4096];      // one word per command in the last frame
static bool fail_finish, fail_reserve;
static int live_gpus;
static bool cpu_access[RMBG_MAX_BUFS];
static uint64_t sizes[RMBG_MAX_BUFS];
static float white;          // the brightest value the last frame was scaled by
static const char *misuse;   // the first broken promise of engine_backend.h

static const char *KERNEL_NAMES[RMBG_K_COUNT] = {
    "add1", "lanczos_h", "lanczos_v", "conv_in", "conv_out", "conv_halo", "conv", "pool", "up4", "up1", "concat", "add",
    "reset", "sigmoid", "matte", "matte_refine", "blur_h", "blur_v", "feather_h", "feather_v", "apply", "luma", "motion",
    "compose", "stats", "warp", "smooth", "down", "color", "fit", "mean", "seed", "reduce", "fill",
};

static void note(const char *fmt, ...) {
    size_t n = strlen(tape);
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tape + n, sizeof(tape) - n, fmt, ap);
    va_end(ap);
}
static void need(uint32_t buf, uint64_t bytes) {
    if (buf >= RMBG_MAX_BUFS || bytes > sizes[buf]) misuse = "a buffer is smaller than its use";
}

RmbgGpu *rmbg_gpu_open(char *err, size_t cap) {
    (void)err; (void)cap;
    memset(sizes, 0, sizeof(sizes));
    memset(cpu_access, 0, sizeof(cpu_access));
    live_gpus++;
    return (RmbgGpu *)calloc(1, sizeof(RmbgGpu));
}
void rmbg_gpu_close(RmbgGpu *g) { live_gpus--; free(g); }
const char *rmbg_gpu_name(const RmbgGpu *g) { (void)g; return "fake"; }
bool rmbg_gpu_load_weights(RmbgGpu *g, const void *map, size_t len, bool *keeps_map, char *err, size_t cap) {
    (void)g; (void)map; (void)err; (void)cap;
    sizes[RMBG_BUF_WEIGHTS] = len;
    *keeps_map = false;
    return true;
}
bool rmbg_gpu_reserve(RmbgGpu *g, uint32_t buf, uint64_t bytes, bool cpu) {
    if (g->in_frame) misuse = "reserve inside a frame";
    if (fail_reserve) return false;
    if (bytes < 16) bytes = 16;
    if (bytes > sizes[buf]) sizes[buf] = bytes;
    cpu_access[buf] |= cpu;
    return true;
}
bool rmbg_gpu_begin(RmbgGpu *g) {
    if (g->in_frame) misuse = "begin inside a frame";
    g->in_frame = true;
    tape[0] = 0;
    return true;
}
void rmbg_gpu_upload(RmbgGpu *g, uint32_t buf, const void *data, uint64_t bytes) {
    (void)g; (void)data;
    need(buf, bytes);
    if (!cpu_access[buf]) misuse = "upload to a buffer without CPU access";
}
void rmbg_gpu_copy(RmbgGpu *g, uint32_t from, uint32_t to, uint64_t bytes) {
    (void)g;
    need(from, bytes);
    need(to, bytes);
    note(to == RMBG_BUF_KEY_ALPHA ? "[key] " : to == RMBG_BUF_FIELD_PREV ? "[field] " : to == RMBG_BUF_PREV_ALPHA ? "[prev] " : "");
}
void rmbg_gpu_run(RmbgGpu *g, RmbgKernel k, const RmbgBind *binds, int n, const void *params, uint32_t bytes,
                  uint32_t x, uint32_t y, uint32_t z) {
    if (!g->in_frame) misuse = "run outside a frame";
    if ((uint32_t)n * 8u + bytes > RMBG_MAX_ARG_BYTES || (bytes > 0 && !params)) misuse = "too many arguments";
    if (x == 0 || y == 0 || z == 0) misuse = "empty run";
    for (int i = 0; i < n; i++) need(binds[i].buf, binds[i].offset + 1u);
    if (k == RMBG_K_LANCZOS_H) memcpy(&white, (const uint8_t *)params + bytes - 4, 4);
    note("%s ", KERNEL_NAMES[k]);
}
bool rmbg_gpu_finish(RmbgGpu *g, const RmbgRead *reads, int n, float *ms, char *err, size_t cap) {
    g->in_frame = false;
    for (int i = 0; i < n; i++) {
        need(reads[i].buf, reads[i].bytes);
        if (!cpu_access[reads[i].buf]) misuse = "read from a buffer without CPU access";
        memset(reads[i].to, 0, reads[i].bytes);
    }
    if (ms) *ms = 1.0f;
    if (fail_finish) snprintf(err, cap, "the fake GPU failed");
    return !fail_finish;
}

// ---- Harness ----

static int fails, passes;

static void check(const char *name, bool ok, const char *fmt, ...) {
    if (ok) {
        passes++;
        return;
    }
    fails++;
    printf("FAIL  %s: ", name);
    va_list ap;
    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n");
}
static void code(const char *name, int got, int want) { check(name, got == want, "got %d, want %d", got, want); }
static void order(const char *name, const char *want) { check(name, strcmp(tape, want) == 0, "\n  got  %s\n  want %s", tape, want); }

// ---- A small model: one convolution, one concat and the sigmoid, for a 32x32 input ----

enum { SLOTS = 3, TENSORS = 2, OPS = 3, FILE_LEN = 32768 };
enum { AT_SLOTS = 64, AT_TENSORS = AT_SLOTS + SLOTS * 16, AT_OPS = AT_TENSORS + TENSORS * 96, AT_CRC = AT_OPS + OPS * 64 };

static uint8_t file[FILE_LEN];

static void p16(size_t at, int v) { uint16_t x = (uint16_t)v; memcpy(file + at, &x, 2); }
static void p32(size_t at, int64_t v) { uint32_t x = (uint32_t)v; memcpy(file + at, &x, 4); }
static void p64(size_t at, uint64_t v) { memcpy(file + at, &v, 8); }
static uint32_t crc(size_t from, size_t to) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = from; i < to; i++) {
        c ^= file[i];
        for (int b = 0; b < 8; b++) c = (c >> 1) ^ (c & 1u ? 0xEDB88320u : 0u);
    }
    return ~c;
}
static void sign(void) {
    p32(60, crc(0, 60));
    p32(AT_CRC, crc(64, AT_CRC));
}
static void op(int i, int type, int in0, int in1, int out, int w, int b) {
    size_t at = AT_OPS + (size_t)i * 64;
    p16(at, type); p16(at + 4, in0); p16(at + 6, in1); p16(at + 8, out);
    p32(at + 12, w); p32(at + 16, b);
    for (int k = 20; k < 36; k += 2) p16(at + (size_t)k, 1);
    const int dims[7] = { 32, 32, 4, 32, 32, 4, 4 };
    for (int k = 0; k < 7; k++) p16(at + 36 + (size_t)k * 2, dims[k]);
}
static void build(void) {
    memset(file, 0, sizeof(file));
    memcpy(file, "RMBGWT01", 8);
    p32(8, 1); p32(12, 1); p32(16, 32); p32(20, 32);
    p32(48, TENSORS); p32(52, OPS); p32(56, SLOTS);
    for (int i = 0; i < SLOTS; i++) p64(AT_SLOTS + (size_t)i * 16, 32 * 32 * 16);
    for (int i = 0; i < TENSORS; i++) {
        p64(AT_TENSORS + (size_t)i * 96 + 80, 16384 + (uint64_t)i * 64);
        p64(AT_TENSORS + (size_t)i * 96 + 88, 64);
    }
    op(0, 1, 0, -1, 1, 0, 1);
    op(1, 4, 0, 1, 2, -1, -1);
    op(2, 6, 2, -1, 1, -1, -1);
    sign();
}

static uint64_t eng;
static char err[512];
static char path[] = "/tmp/brmbg_engine_XXXXXX";

static int open_file(size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(file, 1, len, f) != len || fclose(f) != 0) exit(2);
    memset(err, 0, sizeof(err));
    return rmbg_metal_open((const uint8_t *)path, strlen(path), &eng, (uint8_t *)err, sizeof(err));
}
static void refused(const char *name, const char *want) {
    int rc = open_file(FILE_LEN);
    check(name, rc != 0 && eng == 0 && strstr(err, want), "got %d \"%s\", want \"%s\"", rc, err, want);
    if (rc == 0) rmbg_metal_close(eng);
    build();
}

// ---- Calls ----

enum { W = 64, H = 48 };
static uint8_t src[4 * W * H * 4], rgba[4 * W * H * 4], alpha[4 * W * H];

typedef struct {
    uint32_t w, h, ch, bg, feather, fx;
    bool key, no_rgba, no_alpha;
} Call;

static int infer(Call c) {
    float ms;
    return rmbg_metal_infer(eng, src, c.w ? c.w : W, c.h ? c.h : H, c.ch ? c.ch : 3, c.bg, 9, src, 8, 8, c.feather, c.fx, c.key,
                            rgba, c.no_rgba ? 0 : sizeof(rgba), alpha, c.no_alpha ? 0 : sizeof(alpha), &ms);
}
static int refine(Call c) {
    float ms;
    return rmbg_metal_video_delta_refine(eng, src, c.w ? c.w : W, c.h ? c.h : H, 3, c.bg, 9, src, 8, 8, c.feather, c.fx,
                                         rgba, c.no_rgba ? 0 : sizeof(rgba), alpha, c.no_alpha ? 0 : sizeof(alpha), &ms);
}
static int diff(uint32_t w, uint32_t h) {
    float stats[4], ms;
    return rmbg_metal_video_diff(eng, src, w, h, 3, stats, &ms);
}
static const char *last_error(void) {
    static char buf[512];
    rmbg_metal_last_error(eng, (uint8_t *)buf, sizeof(buf));
    return buf;
}

#define NET "lanczos_h lanczos_v conv concat reset sigmoid "
#define DECON "seed reduce reduce reduce reduce fill fill fill fill "

static void check_model_file(void) {
    build();
    code("a sound file opens", open_file(FILE_LEN), 0);
    uint32_t meta[5];
    uint64_t bytes[2];
    rmbg_metal_info(eng, meta, bytes);
    check("info", meta[0] == 32 && meta[2] == OPS && meta[3] == TENSORS && meta[4] == SLOTS && bytes[0] == FILE_LEN &&
          bytes[1] == SLOTS * 32 * 32 * 16, "wrong values");
    rmbg_metal_close(eng);

    code("a missing file is refused", rmbg_metal_open((const uint8_t *)"/nonexistent/x", 14, &eng, (uint8_t *)err, sizeof(err)) != 0, 1);
    code("an empty file is refused", open_file(0) != 0, 1);
    code("a short file is refused", open_file(60) != 0, 1);
    // A multiple of 4096 only: Linux used to accept it and macOS did not.
    code("a length that is no multiple of 16384 is refused", open_file(FILE_LEN - 4096) != 0, 1);
    check("... and says so", strstr(err, "16384") != NULL, "%s", err);
    file[0] = 'X'; refused("bad magic", "magic");
    p32(16, 31); refused("header changed without its checksum", "header CRC32");
    p16(AT_OPS, 2); refused("tables changed without their checksum", "tables CRC32");
    p32(52, 1 << 20); sign(); refused("op table past the end", "truncated");
    p32(56, 0); sign(); refused("no slots", "CRC32");
    p32(16, 0); sign(); refused("empty model input", "input size");
    p64(AT_TENSORS + 80, 16384 + 32); sign(); refused("unaligned tensor", "tensor");
    p64(AT_TENSORS + 80, 64); sign(); refused("tensor inside the tables", "tensor");
    p64(AT_TENSORS + 88, FILE_LEN); sign(); refused("tensor past the end", "tensor");
    p64(AT_TENSORS + 88, UINT64_MAX - 16000); sign(); refused("tensor size that wraps around", "tensor");
    p16(AT_OPS, 7); sign(); refused("unknown op", "op refers");
    p16(AT_OPS, 0); sign(); refused("op 0", "op refers");
    p16(AT_OPS + 4, SLOTS); sign(); refused("input slot out of range", "op refers");
    p16(AT_OPS + 4, -1); sign(); refused("missing input slot", "op refers");
    p16(AT_OPS + 8, SLOTS); sign(); refused("output slot out of range", "op refers");
    p16(AT_OPS + 64 + 6, -1); sign(); refused("concat without a second input", "op refers");
    p16(AT_OPS + 64 + 6, SLOTS); sign(); refused("second slot out of range", "op refers");
    p32(AT_OPS + 12, TENSORS); sign(); refused("weight tensor out of range", "op refers");
    p32(AT_OPS + 12, -1); sign(); refused("convolution without weights", "op refers");
    p32(AT_OPS + 16, -1); sign(); refused("convolution without a bias", "op refers");
    fail_reserve = true;
    refused("no GPU memory", "GPU memory");
    fail_reserve = false;
    code("no device is left open", live_gpus, 0);
}

static void check_arguments(void) {
    float ms;
    code("no engine", rmbg_metal_infer(0, src, W, H, 3, 0, 0, NULL, 0, 0, 0, 0, 0, rgba, sizeof(rgba), NULL, 0, &ms), -1);
    code("two channels", infer((Call){ .ch = 2 }), -1);
    code("frame that overflows 32 bits", infer((Call){ .w = 1u << 16, .h = 1u << 15 }), -1);
    code("tall frame that overflows the resize buffer", infer((Call){ .w = 1, .h = 1u << 28 }), -1);
    code("feather", infer((Call){ .feather = 4097 }), -1);
    code("background mode", infer((Call){ .bg = 4 }), -1);
    check("the message names the problem", strstr(last_error(), "background mode 4") != NULL, "%s", last_error());
    code("background image without pixels",
         rmbg_metal_infer(eng, src, W, H, 3, 2, 0, NULL, 8, 8, 0, 0, 0, rgba, sizeof(rgba), NULL, 0, &ms), -1);
    code("background image of height 0",
         rmbg_metal_infer(eng, src, W, H, 3, 2, 0, src, 8, 0, 0, 0, 0, rgba, sizeof(rgba), NULL, 0, &ms), -1);
    code("... is fine when no colours are asked for",
         rmbg_metal_infer(eng, src, W, H, 3, 2, 0, NULL, 0, 0, 0, 0, 0, rgba, 0, alpha, sizeof(alpha), &ms), 0);
    code("small RGBA buffer", rmbg_metal_infer(eng, src, W, H, 3, 0, 0, NULL, 0, 0, 0, 0, 0, rgba, 100, NULL, 0, &ms), -20);
    code("small alpha buffer", rmbg_metal_infer(eng, src, W, H, 3, 0, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, alpha, 100, &ms), -21);
    code("supplied matte without one", infer((Call){ .fx = RMBG_EFFECT_SUPPLIED_MASK, .no_alpha = true }), -24);
    code("supplied matte as a keyframe", infer((Call){ .fx = RMBG_EFFECT_SUPPLIED_MASK, .key = true }), -1);
    code("diff without a keyframe", diff(W, H), -2);
    code("refine without a keyframe", refine((Call){0}), -2);
    code("a good call clears the message", infer((Call){0}), 0);
    check("... completely", last_error()[0] == 0, "%s", last_error());
}

// The scan goes 4096 bytes at a time and must see the odd bytes after the last block, but no alpha.
static void check_brightest(void) {
    static uint8_t photo[(4096 * 2 + 40) * 4];
    const uint32_t w = sizeof(photo) / 4;
    float ms;
    const struct { const char *name; uint32_t at; uint8_t value; float want; } cases[] = {
        { "brightest: only alpha is white", 3, 255, 50 },
        { "brightest: in the first block", 9, 200, 200 },
        { "brightest: in the second block", 4096 + 4094, 180, 180 },
        { "brightest: after the last block", sizeof(photo) - 2, 170, 170 },
        { "brightest: white", 4096 * 3, 255, 255 },
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        for (uint32_t i = 0; i < sizeof(photo); i++) photo[i] = (i & 3u) == 3u ? 255 : 50;
        photo[cases[c].at] = cases[c].value;
        static uint8_t alpha[sizeof(photo) / 4];
        code(cases[c].name, rmbg_metal_infer(eng, photo, w, 1, 4, 0, 0, NULL, 0, 0, 0, 0, 0, NULL, 0, alpha, sizeof(alpha), &ms), 0);
        check(cases[c].name, white == 1.0f / cases[c].want, "scaled by %g", white);
    }
}

static void check_pass_order(void) {
    const uint32_t D = RMBG_EFFECT_DECONTAMINATE, R = RMBG_EFFECT_REFINE_EDGES, M = RMBG_EFFECT_SUPPLIED_MASK;
    infer((Call){0});
    order("plain", NET "matte ");
    infer((Call){ .fx = R });
    order("refined edges", NET "down color fit mean matte_refine ");
    infer((Call){ .feather = 2 });
    order("feather, then the colours", NET "matte feather_h feather_v apply ");
    infer((Call){ .fx = D, .feather = 2 });
    order("decontaminate before feathering", NET "matte " DECON "feather_h feather_v apply ");
    infer((Call){ .fx = D, .no_rgba = true });
    order("decontaminate without colours does nothing", NET "matte ");
    infer((Call){ .bg = 3, .fx = D });
    order("blurred background", "blur_h blur_v " NET "matte " DECON "apply ");
    infer((Call){ .bg = 3, .no_rgba = true });
    order("no blur without colours", NET "matte ");
    infer((Call){ .fx = M | D | R, .feather = 1 });
    order("a supplied matte skips the network and the refinement", DECON "feather_h feather_v apply ");
    infer((Call){ .fx = M, .no_rgba = true });
    order("a supplied matte alone runs nothing", "");
}

static void check_video(void) {
    const uint32_t D = RMBG_EFFECT_DECONTAMINATE;
    code("keyframe", infer((Call){ .key = true, .feather = 2 }), 0);
    order("the keyframe is stored before feathering", NET "matte luma [key] feather_h feather_v apply ");
    code("refine before diff", refine((Call){0}), -2);
    code("diff", diff(W, H), 0);
    order("diff", "luma motion compose stats ");
    code("a bad refine", refine((Call){ .bg = 4 }), -1);
    code("... leaves the diff usable", refine((Call){0}), 0);
    order("refine", "warp [field] ");
    code("the diff is spent", refine((Call){0}), -2);
    code("diff of another size", diff(W + 1, H), -2);
    code("diff again", diff(W, H), 0);
    code("a photo in between", infer((Call){ .w = 2 * W, .h = 2 * H }), 0);
    code("... does not disturb the video", refine((Call){ .fx = D, .feather = 1, .bg = 3 }), 0);
    order("refine with everything", "blur_h blur_v warp [field] " DECON "feather_h feather_v apply ");

    code("set smooth", rmbg_metal_video_set_smooth(eng, 0.06f), 0);
    code("smoothing forgets the keyframe", diff(W, H), -2);
    code("keyframe", infer((Call){ .key = true }), 0);
    order("the first smoothed frame has nothing to smooth against", NET "matte luma [key] [prev] apply ");
    code("second frame", infer((Call){0}), 0);
    order("the second is smoothed", NET "matte luma motion stats smooth [prev] apply ");
    code("diff", diff(W, H), 0);
    code("refine", refine((Call){0}), 0);
    order("so is a reused one", "warp stats smooth [field] [prev] apply ");
    code("a smoothed frame of another size", infer((Call){ .w = 2 * W }), 0);
    order("... starts over", NET "matte luma [prev] apply ");
    code("... and drops the keyframe", diff(W, H), -2);

    code("keyframe", infer((Call){ .key = true }), 0);
    fail_finish = true;
    code("a failed diff", diff(W, H), -4);
    check("... passes on the GPU's message", strstr(last_error(), "fake GPU") != NULL, "%s", last_error());
    fail_finish = false;
    code("... drops the keyframe", diff(W, H), -2);
    code("keyframe", infer((Call){ .key = true }), 0);
    fail_finish = true;
    code("a failed frame", infer((Call){0}), -4);
    fail_finish = false;
    code("... drops the keyframe", diff(W, H), -2);
    infer((Call){0});
    order("... and the previous frame", NET "matte luma [prev] apply ");
    code("keyframe", infer((Call){ .key = true }), 0);
    fail_reserve = true;
    code("no memory for the next keyframe", infer((Call){ .key = true }), -3);
    fail_reserve = false;
    code("... drops the old one", diff(W, H), -2);
    rmbg_metal_video_set_smooth(eng, 0.0f);
}

int main(void) {
    int fd = mkstemp(path);
    if (fd < 0) return 2;
    close(fd);
    check_model_file();
    build();
    code("open", open_file(FILE_LEN), 0);
    unlink(path);
    check_arguments();
    check_brightest();
    check_pass_order();
    check_video();
    rmbg_metal_close(eng);
    code("every device was closed", live_gpus, 0);
    float sum;
    code("smoke test", rmbg_metal_smoke_test(NULL, 0, &sum), 0);
    check("the core kept the adapter's rules", misuse == NULL, "%s", misuse ? misuse : "");
    printf("engine host checks: %d passed, %d failed\n", passes, fails);
    return fails != 0;
}
