// Calls the engine's C interface in ways the CLI never does. Build and run with check_engine.sh.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "metal_engine.h"

enum { W = 64, H = 48 };
static uint8_t src[2 * W * 2 * H * 3], rgba[2 * W * 2 * H * 4], alpha[2 * W * 2 * H];
static uint64_t eng;
static int fails;

static void expect(const char *name, int got, int want) {
    printf("%s  %s%s", got == want ? "pass" : "FAIL", name, got == want ? "\n" : "");
    if (got != want) { printf(": got %d, want %d\n", got, want); fails++; }
}
static int infer(uint32_t w, uint32_t h, uint32_t bg_mode, const uint8_t *bg, uint32_t bw, uint32_t bh,
                 uint32_t feather, uint32_t effects, uint32_t key) {
    float ms;
    return rmbg_metal_infer(eng, src, w, h, 3, bg_mode, 9, bg, bw, bh, feather, effects, key,
                            rgba, sizeof(rgba), alpha, sizeof(alpha), &ms);
}
static int plain(uint32_t w, uint32_t h, uint32_t key) { return infer(w, h, 0, NULL, 0, 0, 0, 0, key); }
static int diff(uint32_t w, uint32_t h) {
    float stats[4], ms;
    return rmbg_metal_video_diff(eng, src, w, h, 3, stats, &ms);
}
static int refine(uint32_t bg_mode, uint32_t bw, uint32_t bh) {
    float ms;
    return rmbg_metal_video_delta_refine(eng, src, W, H, 3, bg_mode, 9, NULL, bw, bh, 0, 0,
                                         rgba, sizeof(rgba), alpha, sizeof(alpha), &ms);
}

int main(int argc, char **argv) {
    uint8_t err[512] = {0};
    if (argc != 2 || rmbg_metal_open((const uint8_t *)argv[1], strlen(argv[1]), &eng, err, sizeof(err)) != 0) {
        fprintf(stderr, "cannot open the weights: %s\n", err);
        return 2;
    }
    for (size_t i = 0; i < sizeof(src); i++) src[i] = (uint8_t)(i * 7u + i / 191u);

    expect("image background without pixels is refused", infer(W, H, 2, NULL, 32, 32, 0, 0, 0), -1);
    expect("image background of width 0 is refused", infer(W, H, 2, rgba, 0, 32, 0, 0, 0), -1);
    expect("unknown background mode is refused", infer(W, H, 4, NULL, 0, 0, 0, 0, 0), -1);
    expect("huge feather radius is refused", infer(W, H, 0, NULL, 0, 0, 1u << 31, 0, 0), -1);
    expect("supplied mask cannot be a keyframe", infer(W, H, 0, NULL, 0, 0, 0, RMBG_EFFECT_SUPPLIED_MASK, 1), -1);
    expect("diff without a keyframe is refused", diff(W, H), -2);

    expect("keyframe", plain(W, H, 1), 0);
    expect("diff", diff(W, H), 0);
    expect("refine with a bad background is refused", refine(2, 32, 32), -1);
    expect("refine", refine(0, 0, 0), 0);
    expect("refine needs a new diff", refine(0, 0, 0), -2);

    expect("set smooth", rmbg_metal_video_set_smooth(eng, 0.06f), 0);
    expect("diff after set smooth needs a new keyframe", diff(W, H), -2);
    expect("keyframe after set smooth", plain(W, H, 1), 0);
    expect("another size in between", plain(2 * W, 2 * H, 0), 0);
    expect("diff at the old size needs a new keyframe", diff(W, H), -2);
    expect("keyframe again", plain(W, H, 1), 0);
    expect("diff again", diff(W, H), 0);
    rmbg_metal_close(eng);

    for (int i = 0; i < 3; i++) {
        if (rmbg_metal_open((const uint8_t *)argv[1], strlen(argv[1]), &eng, err, sizeof(err)) != 0) fails++;
        else rmbg_metal_close(eng);
    }
    printf(fails ? "%d engine checks failed\n" : "all engine checks passed\n", fails);
    return fails != 0;
}
