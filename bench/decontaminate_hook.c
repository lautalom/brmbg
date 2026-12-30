// Test hook for bench/decontaminate_quality.py: runs the real decontamination kernels on a given alpha.
#include "../pkg/rmbg_metal/csrc/vulkan_engine.c"

static struct RmbgMetalEngine *hook_engine;

// out_rgba gets the estimated foreground colour, with the given alpha.
int decontaminate_hook(const uint8_t *src, const uint8_t *alpha, uint32_t w, uint32_t h, uint8_t *out_rgba) {
    struct RmbgMetalEngine *e = hook_engine;
    char err[256] = {0};
    if (!e) {
        e = (struct RmbgMetalEngine *)calloc(1, sizeof(*e));
        if (!e || !init_vk(e, err, sizeof(err))) return -1;
        hook_engine = e;
    }
    size_t pix = (size_t)w * h, src_bytes = pix * 3u, rgba_bytes = pix * 4u;
    static VkBuf alpha_host;
    DeconLevels levels = decon_levels(w, h);
    if (!ensure_host_buf(e, &e->src_host, src_bytes) || !ensure_dev_buf(e, &e->src_dev, src_bytes) ||
        !ensure_host_buf(e, &alpha_host, pix) || !ensure_dev_buf(e, &e->out_alpha_dev, pix) ||
        !ensure_dev_buf(e, &e->out_rgba_dev, rgba_bytes) || !ensure_host_buf(e, &e->out_rgba_host, rgba_bytes) ||
        !ensure_dev_buf(e, &e->decon_dev, levels.bytes)) return -2;
    memcpy(e->src_host.mapped, src, src_bytes);
    memcpy(alpha_host.mapped, alpha, pix);

    if (!begin_cmd(e, false)) return -3;
    copy_buf(e, &e->src_host, &e->src_dev, src_bytes);
    copy_buf(e, &alpha_host, &e->out_alpha_dev, pix);
    barrier_xfer_to_compute(e);
    record_decontaminate(e, &levels, w, h, 3u);
    barrier_compute(e);
    PcApplyComp ac = {
        .alpha = e->out_alpha_dev.addr, .src = e->src_dev.addr, .out_rgba = e->out_rgba_dev.addr,
        .dst_w = w, .dst_h = h, .src_ch = 3u, .write_rgba = 1u, .stretch = 1u,
    };
    decon_apply_args(e, &levels, &ac);
    dispatch(e, P_APPLY_COMP, &ac, sizeof(ac), div_up(w, 16u), div_up(h, 16u), 1u);
    barrier_compute_to_xfer(e);
    copy_buf(e, &e->out_rgba_dev, &e->out_rgba_host, rgba_bytes);
    barrier_xfer_to_host(e);
    if (!submit_wait(e, false, 0.0, NULL)) return -4;
    memcpy(out_rgba, e->out_rgba_host.mapped, rgba_bytes);
    return 0;
}
