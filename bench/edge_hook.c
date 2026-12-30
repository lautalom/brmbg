// Test hook for bench/edge_quality.py: runs the real upsampling kernels on a given probability map.
#include "../pkg/rmbg_metal/csrc/vulkan_engine.c"

static struct RmbgMetalEngine *hook_engine;

int edge_hook(
    const uint8_t *src, uint32_t w, uint32_t h, uint32_t ch,
    const float *prob, uint32_t n, int refine, uint8_t *out_alpha
) {
    struct RmbgMetalEngine *e = hook_engine;
    char err[256] = {0};
    if (!e) {
        e = (struct RmbgMetalEngine *)calloc(1, sizeof(*e));
        if (!e || !init_vk(e, err, sizeof(err))) return -1;
        if (!alloc_buf(e, &e->minmax_buf, 16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false)) return -2;
        hook_engine = e;
    }
    size_t src_bytes = (size_t)w * h * ch, pix = (size_t)w * h, prob_bytes = (size_t)n * n * 4u;
    static VkBuf prob_host, prob_dev;
    if (!ensure_host_buf(e, &e->src_host, src_bytes) || !ensure_dev_buf(e, &e->src_dev, src_bytes) ||
        !ensure_host_buf(e, &prob_host, prob_bytes) || !ensure_dev_buf(e, &prob_dev, prob_bytes) ||
        !ensure_dev_buf(e, &e->out_alpha_dev, pix) || !ensure_host_buf(e, &e->out_alpha_host, pix) ||
        !ensure_dev_buf(e, &e->refine_dev, (uint64_t)n * n * 40u)) return -3;
    memcpy(e->src_host.mapped, src, src_bytes);
    memcpy(prob_host.mapped, prob, prob_bytes);

    if (!begin_cmd(e, false)) return -4;
    copy_buf(e, &e->src_host, &e->src_dev, src_bytes);
    copy_buf(e, &prob_host, &prob_dev, prob_bytes);
    barrier_xfer_to_compute(e);
    PcComposite cmp = {
        .prob = prob_dev.addr, .mm = e->minmax_buf.addr, .src = e->src_dev.addr,
        .out_alpha = e->out_alpha_dev.addr,
        .prob_w = n, .prob_h = n, .dst_w = w, .dst_h = h, .src_ch = ch,
        .write_alpha = 1u, .stretch = 0u,
    };
    if (refine) {
        uint64_t ab = 0, gate = 0;
        record_refine(e, prob_dev.addr, n, n, w, h, ch, 1.0f / 255.0f, 0u, &ab, &gate);
        barrier_compute(e);
        PcCompositeRefine rc = { cmp, ab, gate, 1.0f / 255.0f };
        dispatch(e, P_COMPOSITE_REFINE, &rc, sizeof(rc), div_up(w, 16u), div_up(h, 16u), 1u);
    } else {
        dispatch(e, P_COMPOSITE, &cmp, sizeof(cmp), div_up(w, 16u), div_up(h, 16u), 1u);
    }
    barrier_compute_to_xfer(e);
    copy_buf(e, &e->out_alpha_dev, &e->out_alpha_host, pix);
    barrier_xfer_to_host(e);
    if (!submit_wait(e, false, 0.0, NULL)) return -5;
    memcpy(out_alpha, e->out_alpha_host.mapped, pix);
    return 0;
}
