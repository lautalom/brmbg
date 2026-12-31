#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include "vulkan/vulkan.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "metal_engine.h"

#ifndef VK_VALVE_shader_mixed_float_dot_product
#define VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME "VK_VALVE_shader_mixed_float_dot_product"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE ((VkStructureType)1000673000)
typedef struct {
    VkStructureType sType;
    void *pNext;
    VkBool32 shaderMixedFloatDotProductFloat16AccFloat32;
    VkBool32 shaderMixedFloatDotProductFloat16AccFloat16;
    VkBool32 shaderMixedFloatDotProductBFloat16Acc;
    VkBool32 shaderMixedFloatDotProductFloat8AccFloat32;
} VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE;
#endif

#define RMBG_MAGIC "RMBGWT01"
#define RMBG_VERSION 1u
#define RMBG_PAGE_SIZE 16384u
#define RMBG_TENSOR_ALIGN 64u

#define OP_CONV2D 1u
#define OP_MAXPOOL2D 2u
#define OP_UPSAMPLE_BILINEAR 3u
#define OP_CONCAT 4u
#define OP_ADD 5u
#define OP_SIGMOID 6u

#define FLAG_FUSE_RELU (1u << 0)
#define FLAG_CONV_IN_4CH (1u << 4)
#define FLAG_CONV_OUT_1CH (1u << 5)


enum { PUSH_BYTES = 128, MAX_DEVICES = 16, MAX_QFAM = 16, COPIERS = 4, COPY_CHUNK = 8 << 20 };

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
} RmbgHeader;

typedef struct {
    uint64_t max_bytes;
    uint32_t max_c;
    uint32_t flags;
} RmbgSlotDesc;

typedef struct {
    char name[56];
    uint16_t dtype;
    uint16_t ndims;
    uint32_t crc32;
    uint32_t dims[4];
    uint64_t offset;
    uint64_t nbytes;
} RmbgTensorDesc;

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
} RmbgOpDesc;
#pragma pack(pop)

_Static_assert(sizeof(RmbgHeader) == 64, "header size");
_Static_assert(sizeof(RmbgSlotDesc) == 16, "slot size");
_Static_assert(sizeof(RmbgTensorDesc) == 96, "tensor size");
_Static_assert(sizeof(RmbgOpDesc) == 64, "op size");

// Push constant structs (scalar layout matching kernels.comp)
typedef struct { uint64_t a, b, c; uint32_t count; } PcSmoke;
typedef struct {
    uint64_t src, dst;
    uint32_t src_w, src_h, src_ch, dst_w, dst_h;
    float mean0, mean1, mean2, std0, std1, std2, max_px_inv;
} PcPreprocess;
typedef struct {
    uint64_t x, w, b, out_p;
    uint32_t h_in, w_in, c_in, h_out, w_out, c_out;
    uint32_t kh, kw, sh, sw, ph, pw, dh, dw;
    uint32_t n_pad, fuse_relu;
} PcConv;
typedef struct {
    uint64_t x, out_p;
    uint32_t h_in, w_in, c_in, h_out, w_out, c_in1, mode_flags;
} PcUnary;
typedef struct {
    uint64_t a, b, out_p;
    uint32_t h_in, w_in, c_in, h_out, w_out, c_in1, mode_flags;
} PcBinary;
typedef struct { uint64_t mm; } PcResetMm;
typedef struct { uint64_t x, out_p, mm; uint32_t count; } PcSigmoid;
typedef struct {
    uint64_t prob, mm, src, bg, out_rgba, out_alpha;
    uint32_t prob_w, prob_h, dst_w, dst_h, src_ch;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h, write_rgba, write_alpha, stretch;
} PcComposite;
typedef struct {
    uint64_t src, tmp;
    uint32_t w, h, src_ch, radius;
} PcBlur;
typedef struct {
    uint64_t in_a, out_a;
    uint32_t w, h, radius;
} PcFeather;
typedef struct {
    uint64_t alpha, src, bg, out_rgba;
    uint32_t prob_w, prob_h, dst_w, dst_h, src_ch;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h, write_rgba, write_alpha, stretch;
    uint64_t level;
    uint32_t lw, lh;
    uint64_t near;
    uint32_t nw, nh, near_px;
} PcApplyComp;
typedef struct {
    uint64_t src, luma;
    uint32_t src_w, src_h, src_ch, qw, qh;
} PcLuma;
typedef struct {
    uint64_t cur, prev, motion;
    uint32_t qw, qh, bw, bh;
} PcMotion;
typedef struct {
    uint64_t cur_src, key_src, key_alpha, motion, prev_field, field;
    uint32_t src_w, src_h, src_ch, bw, bh, has_prev;
} PcCompose;
typedef struct {
    uint64_t field, out4;
    uint32_t count;
} PcStats;
typedef struct {
    uint64_t cur_src, key_src, key_alpha, bg, out_rgba, out_alpha, field;
    uint32_t src_w, src_h, src_ch;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h, write_rgba, write_alpha, bw, bh;
} PcWarp;
typedef struct {
    uint64_t cur_src, prev_src, prev_alpha, alpha, motion, stats;
    uint32_t src_w, src_h, src_ch, bw, bh;
    float cut;
} PcSmooth;
typedef struct {
    uint64_t prob, mm, src, low;
    uint32_t prob_w, prob_h, src_w, src_h, src_ch, stretch;
    float max_px_inv;
} PcRefineDown;
typedef struct { uint64_t in0, out0; uint32_t w, h; } PcRefineStep;
typedef struct { uint64_t low, q, ab; uint32_t w, h; } PcRefineFit;
typedef struct {
    PcComposite base;
    uint64_t ab, gate;
    float max_px_inv;
} PcCompositeRefine;
typedef struct {
    uint64_t alpha, src, level;
    uint32_t w, h, src_ch, lw, lh;
} PcDeconSeed;
typedef struct { uint64_t in0, out0; uint32_t in_w, in_h, out_w, out_h; } PcDeconStep;

_Static_assert(sizeof(PcSmoke) <= PUSH_BYTES, "PcSmoke");
_Static_assert(sizeof(PcPreprocess) <= PUSH_BYTES, "PcPreprocess");
_Static_assert(sizeof(PcConv) <= PUSH_BYTES, "PcConv");
_Static_assert(sizeof(PcUnary) <= PUSH_BYTES, "PcUnary");
_Static_assert(sizeof(PcBinary) <= PUSH_BYTES, "PcBinary");
_Static_assert(sizeof(PcResetMm) <= PUSH_BYTES, "PcResetMm");
_Static_assert(sizeof(PcSigmoid) <= PUSH_BYTES, "PcSigmoid");
_Static_assert(sizeof(PcComposite) <= PUSH_BYTES, "PcComposite");
_Static_assert(sizeof(PcBlur) <= PUSH_BYTES, "PcBlur");
_Static_assert(sizeof(PcFeather) <= PUSH_BYTES, "PcFeather");
_Static_assert(sizeof(PcApplyComp) <= PUSH_BYTES, "PcApplyComp");
_Static_assert(sizeof(PcLuma) <= PUSH_BYTES, "PcLuma");
_Static_assert(sizeof(PcMotion) <= PUSH_BYTES, "PcMotion");
_Static_assert(sizeof(PcCompose) <= PUSH_BYTES, "PcCompose");
_Static_assert(sizeof(PcStats) <= PUSH_BYTES, "PcStats");
_Static_assert(sizeof(PcWarp) <= PUSH_BYTES, "PcWarp");
_Static_assert(sizeof(PcSmooth) <= PUSH_BYTES, "PcSmooth");
_Static_assert(sizeof(PcRefineDown) <= PUSH_BYTES, "PcRefineDown");
_Static_assert(sizeof(PcRefineStep) <= PUSH_BYTES, "PcRefineStep");
_Static_assert(sizeof(PcRefineFit) <= PUSH_BYTES, "PcRefineFit");
_Static_assert(sizeof(PcCompositeRefine) <= PUSH_BYTES, "PcCompositeRefine");
_Static_assert(sizeof(PcDeconSeed) <= PUSH_BYTES, "PcDeconSeed");
_Static_assert(sizeof(PcDeconStep) <= PUSH_BYTES, "PcDeconStep");

// Embedded SPIR-V modules
#define SPV_DECL(name) \
    static const uint32_t CODE_##name[] = { \
        _Pragma("GCC diagnostic push") \
        _Pragma("GCC diagnostic ignored \"-Wpedantic\"") \
        0 \
        _Pragma("GCC diagnostic pop") \
    };

#undef SPV_DECL

static const uint32_t CODE_fp16_add_one[] = {
#include "spirv/fp16_add_one.inc"
};
static const uint32_t CODE_preprocess_lanczos_h[] = {
#include "spirv/preprocess_lanczos_h.inc"
};
static const uint32_t CODE_preprocess_lanczos_v[] = {
#include "spirv/preprocess_lanczos_v.inc"
};
static const uint32_t CODE_conv2d_in_3ch[] = {
#include "spirv/conv2d_in_3ch.inc"
};
static const uint32_t CODE_conv2d_out_1ch[] = {
#include "spirv/conv2d_out_1ch.inc"
};
static const uint32_t CODE_conv2d_halo_n64[] = {
#include "spirv/conv2d_halo_n64.inc"
};
static const uint32_t CODE_conv2d_tiled[] = {
#include "spirv/conv2d_tiled.inc"
};
static const uint32_t CODE_conv2d_halo_n64_dot[] = {
#include "spirv/conv2d_halo_n64_dot.inc"
};
static const uint32_t CODE_conv2d_tiled_dot[] = {
#include "spirv/conv2d_tiled_dot.inc"
};
static const uint32_t CODE_maxpool2d_2x2[] = {
#include "spirv/maxpool2d_2x2.inc"
};
static const uint32_t CODE_upsample_vec4[] = {
#include "spirv/upsample_vec4.inc"
};
static const uint32_t CODE_upsample_scalar[] = {
#include "spirv/upsample_scalar.inc"
};
static const uint32_t CODE_concat_channels[] = {
#include "spirv/concat_channels.inc"
};
static const uint32_t CODE_add_fp16[] = {
#include "spirv/add_fp16.inc"
};
static const uint32_t CODE_reset_minmax[] = {
#include "spirv/reset_minmax.inc"
};
static const uint32_t CODE_sigmoid_minmax[] = {
#include "spirv/sigmoid_minmax.inc"
};
static const uint32_t CODE_stretch_composite[] = {
#include "spirv/stretch_composite.inc"
};
static const uint32_t CODE_bg_blur_h[] = {
#include "spirv/bg_blur_h.inc"
};
static const uint32_t CODE_bg_blur_v[] = {
#include "spirv/bg_blur_v.inc"
};
static const uint32_t CODE_feather_h[] = {
#include "spirv/feather_h.inc"
};
static const uint32_t CODE_feather_v[] = {
#include "spirv/feather_v.inc"
};
static const uint32_t CODE_apply_composite[] = {
#include "spirv/apply_composite.inc"
};
static const uint32_t CODE_temporal_luma[] = {
#include "spirv/temporal_luma.inc"
};
static const uint32_t CODE_temporal_motion[] = {
#include "spirv/temporal_motion.inc"
};
static const uint32_t CODE_temporal_compose[] = {
#include "spirv/temporal_compose.inc"
};
static const uint32_t CODE_temporal_stats[] = {
#include "spirv/temporal_stats.inc"
};
static const uint32_t CODE_temporal_warp[] = {
#include "spirv/temporal_warp.inc"
};
static const uint32_t CODE_temporal_smooth[] = {
#include "spirv/temporal_smooth.inc"
};
static const uint32_t CODE_refine_down[] = {
#include "spirv/refine_down.inc"
};
static const uint32_t CODE_refine_color[] = {
#include "spirv/refine_color.inc"
};
static const uint32_t CODE_refine_fit[] = {
#include "spirv/refine_fit.inc"
};
static const uint32_t CODE_refine_mean[] = {
#include "spirv/refine_mean.inc"
};
static const uint32_t CODE_stretch_composite_refine[] = {
#include "spirv/stretch_composite_refine.inc"
};
static const uint32_t CODE_decon_seed[] = {
#include "spirv/decon_seed.inc"
};
static const uint32_t CODE_decon_reduce[] = {
#include "spirv/decon_reduce.inc"
};
static const uint32_t CODE_decon_fill[] = {
#include "spirv/decon_fill.inc"
};

enum PipeId {
    P_FP16_ADD = 0,
    P_LANCZOS_H,
    P_LANCZOS_V,
    P_CONV_IN,
    P_CONV_OUT1,
    P_CONV_HALO_N64,
    P_CONV_TILED,
    P_MAXPOOL,
    P_UPSAMPLE_V4,
    P_UPSAMPLE_S,
    P_CONCAT,
    P_ADD,
    P_RESET_MM,
    P_SIGMOID_MM,
    P_COMPOSITE,
    P_BLUR_H,
    P_BLUR_V,
    P_FEATHER_H,
    P_FEATHER_V,
    P_APPLY_COMP,
    P_LUMA,
    P_MOTION,
    P_COMPOSE,
    P_STATS,
    P_WARP,
    P_SMOOTH,
    P_REFINE_DOWN,
    P_REFINE_COLOR,
    P_REFINE_FIT,
    P_REFINE_MEAN,
    P_COMPOSITE_REFINE,
    P_DECON_SEED,
    P_DECON_REDUCE,
    P_DECON_FILL,
    P_COUNT
};

typedef struct {
    const char *name;
    const uint32_t *code;
    size_t bytes;
} KernelSpec;

#define KSPEC(n) { #n, CODE_##n, sizeof(CODE_##n) }
static const KernelSpec BASE_KERNELS[P_COUNT] = {
    KSPEC(fp16_add_one),
    KSPEC(preprocess_lanczos_h),
    KSPEC(preprocess_lanczos_v),
    KSPEC(conv2d_in_3ch),
    KSPEC(conv2d_out_1ch),
    KSPEC(conv2d_halo_n64),
    KSPEC(conv2d_tiled),
    KSPEC(maxpool2d_2x2),
    KSPEC(upsample_vec4),
    KSPEC(upsample_scalar),
    KSPEC(concat_channels),
    KSPEC(add_fp16),
    KSPEC(reset_minmax),
    KSPEC(sigmoid_minmax),
    KSPEC(stretch_composite),
    KSPEC(bg_blur_h),
    KSPEC(bg_blur_v),
    KSPEC(feather_h),
    KSPEC(feather_v),
    KSPEC(apply_composite),
    KSPEC(temporal_luma),
    KSPEC(temporal_motion),
    KSPEC(temporal_compose),
    KSPEC(temporal_stats),
    KSPEC(temporal_warp),
    KSPEC(temporal_smooth),
    KSPEC(refine_down),
    KSPEC(refine_color),
    KSPEC(refine_fit),
    KSPEC(refine_mean),
    KSPEC(stretch_composite_refine),
    KSPEC(decon_seed),
    KSPEC(decon_reduce),
    KSPEC(decon_fill),
};

#define VK_FUNCS(F) \
    F(vkDestroyInstance) \
    F(vkEnumeratePhysicalDevices) \
    F(vkEnumerateDeviceExtensionProperties) \
    F(vkGetPhysicalDeviceProperties) \
    F(vkGetPhysicalDeviceFeatures2) \
    F(vkGetPhysicalDeviceMemoryProperties) \
    F(vkGetPhysicalDeviceQueueFamilyProperties) \
    F(vkCreateDevice) \
    F(vkDestroyDevice) \
    F(vkDeviceWaitIdle) \
    F(vkGetDeviceQueue) \
    F(vkCreateBuffer) \
    F(vkDestroyBuffer) \
    F(vkGetBufferMemoryRequirements) \
    F(vkAllocateMemory) \
    F(vkFreeMemory) \
    F(vkBindBufferMemory) \
    F(vkMapMemory) \
    F(vkGetBufferDeviceAddress) \
    F(vkCreatePipelineLayout) \
    F(vkDestroyPipelineLayout) \
    F(vkCreateShaderModule) \
    F(vkDestroyShaderModule) \
    F(vkCreateComputePipelines) \
    F(vkDestroyPipeline) \
    F(vkCreateCommandPool) \
    F(vkDestroyCommandPool) \
    F(vkAllocateCommandBuffers) \
    F(vkBeginCommandBuffer) \
    F(vkEndCommandBuffer) \
    F(vkCmdBindPipeline) \
    F(vkCmdPushConstants) \
    F(vkCmdDispatch) \
    F(vkCmdPipelineBarrier) \
    F(vkCmdCopyBuffer) \
    F(vkCreateFence) \
    F(vkDestroyFence) \
    F(vkResetFences) \
    F(vkWaitForFences) \
    F(vkQueueSubmit) \
    F(vkCreateQueryPool) \
    F(vkDestroyQueryPool) \
    F(vkCmdResetQueryPool) \
    F(vkCmdWriteTimestamp) \
    F(vkGetQueryPoolResults)

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    uint64_t size;
    uint64_t addr;
    void *mapped;
} VkBuf;

struct RmbgMetalEngine {
    void *lib;
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties mem_props;
    float timestamp_period_ns;
    bool has_timestamps;
    bool has_mixed_dot;
    char dev_name[256];

#define DECL_FN(n) PFN_##n n;
    VK_FUNCS(DECL_FN)
#undef DECL_FN

    VkPipelineLayout layout;
    VkPipeline pipelines[P_COUNT];
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool qpool;

    RmbgHeader header;
    RmbgSlotDesc *slots;
    RmbgTensorDesc *tensors;
    RmbgOpDesc *ops;
    uint64_t arena_bytes;
    int32_t final_slot;

    VkBuf weights;
    VkBuf *slot_bufs;

    VkBuf minmax_buf;
    VkBuf stats_host;
    VkBuf src_host;
    VkBuf src_dev;
    VkBuf bg_host;
    VkBuf bg_dev;
    VkBuf out_rgba_dev;
    VkBuf out_rgba_host;
    VkBuf out_alpha_dev;
    VkBuf out_alpha_host;
    VkBuf tmp_alpha_dev;
    VkBuf lanczos_tmp_dev;
    VkBuf refine_dev;
    VkBuf decon_dev;
    VkBuf blur_tmp_dev;
    VkBuf blur_dst_dev;

    VkBuf q_cur, q_prev, motion_dev, field_cur, field_prev;
    VkBuf prev_src_dev, prev_alpha_dev;
    uint32_t t_w, t_h, t_ch;
    int has_q_prev, has_field, has_smooth_prev, diff_ready;
    float smooth_cut;
    VkBuf key_src_dev;
    VkBuf key_alpha_dev;
    uint32_t key_w, key_h, key_ch;
    int has_keyframe;

    char last_err[512];
};

static uint32_t rmbg_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

static uint32_t div_up(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) {
            return (int)i;
        }
    }
    return -1;
}

static void free_buf(struct RmbgMetalEngine *e, VkBuf *b) {
    if (!b) return;
    if (b->buf) e->vkDestroyBuffer(e->device, b->buf, NULL);
    if (b->mem) e->vkFreeMemory(e->device, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static bool alloc_buf(
    struct RmbgMetalEngine *e,
    VkBuf *b,
    uint64_t bytes,
    VkMemoryPropertyFlags req,
    VkMemoryPropertyFlags pref,
    bool map_it
) {
    if (bytes == 0) bytes = 16;
    bytes = align_up_u64(bytes, 4096u);
    memset(b, 0, sizeof(*b));
    VkBufferCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
               | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
               | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    if (e->vkCreateBuffer(e->device, &ci, NULL, &b->buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr;
    e->vkGetBufferMemoryRequirements(e->device, b->buf, &mr);
    int mt = -1;
    if (pref) mt = find_mem_type(&e->mem_props, mr.memoryTypeBits, req | pref);
    if (mt < 0) mt = find_mem_type(&e->mem_props, mr.memoryTypeBits, req);
    if (mt < 0) {
        free_buf(e, b);
        return false;
    }
    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (e->vkAllocateMemory(e->device, &ai, NULL, &b->mem) != VK_SUCCESS) {
        free_buf(e, b);
        return false;
    }
    if (e->vkBindBufferMemory(e->device, b->buf, b->mem, 0) != VK_SUCCESS) {
        free_buf(e, b);
        return false;
    }
    if (map_it) {
        if (e->vkMapMemory(e->device, b->mem, 0, VK_WHOLE_SIZE, 0, &b->mapped) != VK_SUCCESS) {
            free_buf(e, b);
            return false;
        }
    }
    VkBufferDeviceAddressInfo bda = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = b->buf,
    };
    b->addr = e->vkGetBufferDeviceAddress(e->device, &bda);
    b->size = bytes;
    return true;
}

static bool ensure_dev_buf(struct RmbgMetalEngine *e, VkBuf *b, uint64_t need) {
    if (need == 0) need = 16;
    if (b->buf && b->size >= need) return true;
    free_buf(e, b);
    return alloc_buf(e, b, need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
}

static bool ensure_host_buf(struct RmbgMetalEngine *e, VkBuf *b, uint64_t need) {
    if (need == 0) need = 16;
    if (b->buf && b->size >= need) return true;
    free_buf(e, b);
    VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    return alloc_buf(e, b, need, req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
}

static bool supports_features(struct RmbgMetalEngine *e, VkPhysicalDevice pd, bool *out_dot) {
    VkPhysicalDeviceProperties props;
    e->vkGetPhysicalDeviceProperties(pd, &props);
    if (props.apiVersion < VK_API_VERSION_1_2) return false;

    uint32_t ext_n = 0;
    bool has_dot_ext = false;
    if (e->vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_n, NULL) == VK_SUCCESS && ext_n > 0) {
        VkExtensionProperties *exts = (VkExtensionProperties *)malloc(ext_n * sizeof(VkExtensionProperties));
        if (exts) {
            if (e->vkEnumerateDeviceExtensionProperties(pd, NULL, &ext_n, exts) == VK_SUCCESS) {
                for (uint32_t i = 0; i < ext_n; i++) {
                    if (strcmp(exts[i].extensionName, VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME) == 0) {
                        has_dot_ext = true;
                        break;
                    }
                }
            }
            free(exts);
        }
    }

    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
    };
    VkPhysicalDeviceVulkan12Features v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = has_dot_ext ? &dot : NULL,
    };
    VkPhysicalDeviceVulkan11Features v11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &v12,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &v11,
    };
    e->vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!v11.storageBuffer16BitAccess || !v12.storageBuffer8BitAccess || !v12.shaderInt8 ||
        !v12.shaderFloat16 || !v12.bufferDeviceAddress || !v12.scalarBlockLayout ||
        !f2.features.shaderInt64) {
        return false;
    }
    if (out_dot) *out_dot = has_dot_ext && dot.shaderMixedFloatDotProductFloat16AccFloat32;
    return true;
}

static int device_rank(VkPhysicalDeviceType t) {
    switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_OTHER: return 1;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return 0;
        default: return 0;
    }
}

typedef struct {
    struct RmbgMetalEngine *eng;
    int idx;
    const KernelSpec *spec;
    VkResult res;
} PipeBuild;

static void *build_pipe_worker(void *arg) {
    PipeBuild *pb = (PipeBuild *)arg;
    struct RmbgMetalEngine *e = pb->eng;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = pb->spec->bytes,
        .pCode = pb->spec->code,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    pb->res = e->vkCreateShaderModule(e->device, &smci, NULL, &mod);
    if (pb->res != VK_SUCCESS) return NULL;
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = e->layout,
    };
    pb->res = e->vkCreateComputePipelines(e->device, VK_NULL_HANDLE, 1, &cpci, NULL, &e->pipelines[pb->idx]);
    e->vkDestroyShaderModule(e->device, mod, NULL);
    return NULL;
}

static void destroy_vk(struct RmbgMetalEngine *e) {
    if (!e) return;
    if (e->device) {
        e->vkDeviceWaitIdle(e->device);
        free_buf(e, &e->weights);
        if (e->slot_bufs) {
            for (uint32_t i = 0; i < e->header.num_slots; i++) free_buf(e, &e->slot_bufs[i]);
            free(e->slot_bufs);
            e->slot_bufs = NULL;
        }
        free_buf(e, &e->minmax_buf);
        free_buf(e, &e->stats_host);
        free_buf(e, &e->src_host);
        free_buf(e, &e->src_dev);
        free_buf(e, &e->bg_host);
        free_buf(e, &e->bg_dev);
        free_buf(e, &e->out_rgba_dev);
        free_buf(e, &e->out_rgba_host);
        free_buf(e, &e->out_alpha_dev);
        free_buf(e, &e->out_alpha_host);
        free_buf(e, &e->tmp_alpha_dev);
        free_buf(e, &e->lanczos_tmp_dev);
        free_buf(e, &e->refine_dev);
        free_buf(e, &e->decon_dev);
        free_buf(e, &e->blur_tmp_dev);
        free_buf(e, &e->blur_dst_dev);
        free_buf(e, &e->q_cur);
        free_buf(e, &e->q_prev);
        free_buf(e, &e->motion_dev);
        free_buf(e, &e->field_cur);
        free_buf(e, &e->field_prev);
        free_buf(e, &e->prev_src_dev);
        free_buf(e, &e->prev_alpha_dev);
        free_buf(e, &e->key_src_dev);
        free_buf(e, &e->key_alpha_dev);
        for (int i = 0; i < P_COUNT; i++) {
            if (e->pipelines[i]) e->vkDestroyPipeline(e->device, e->pipelines[i], NULL);
        }
        if (e->layout) e->vkDestroyPipelineLayout(e->device, e->layout, NULL);
        if (e->qpool) e->vkDestroyQueryPool(e->device, e->qpool, NULL);
        if (e->fence) e->vkDestroyFence(e->device, e->fence, NULL);
        if (e->pool) e->vkDestroyCommandPool(e->device, e->pool, NULL);
        e->vkDestroyDevice(e->device, NULL);
    }
    if (e->instance && e->vkDestroyInstance) e->vkDestroyInstance(e->instance, NULL);
    if (e->lib) dlclose(e->lib);
    free(e->slots);
    free(e->tensors);
    free(e->ops);
    free(e);
}

static bool init_vk(struct RmbgMetalEngine *e, char *err, size_t err_cap) {
    e->lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!e->lib) {
        set_err(err, err_cap, "libvulkan.so.1 not found");
        return false;
    }
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(e->lib, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance ci_fn = gipa ? (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance") : NULL;
    if (!ci_fn) {
        set_err(err, err_cap, "invalid libvulkan.so.1");
        return false;
    }
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "brmbg",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkResult r = ci_fn(&ici, NULL, &e->instance);
    if (r != VK_SUCCESS) {
        set_err(err, err_cap, "vkCreateInstance failed (%d)", r);
        return false;
    }
#define LOAD_VK(n) if (!(e->n = (PFN_##n)gipa(e->instance, #n))) { set_err(err, err_cap, "missing Vulkan symbol " #n); return false; }
    VK_FUNCS(LOAD_VK)
#undef LOAD_VK

    uint32_t dev_n = MAX_DEVICES;
    VkPhysicalDevice devs[MAX_DEVICES];
    r = e->vkEnumeratePhysicalDevices(e->instance, &dev_n, devs);
    if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || dev_n == 0) {
        set_err(err, err_cap, "no Vulkan devices found");
        return false;
    }

    int best_rank = -1;
    uint32_t best_qfam = 0;
    bool best_dot = false;
    bool best_ts = false;
    VkPhysicalDevice best_pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties best_props;
    memset(&best_props, 0, sizeof(best_props));

    for (uint32_t i = 0; i < dev_n; i++) {
        bool has_dot = false;
        if (!supports_features(e, devs[i], &has_dot)) continue;
        uint32_t qn = MAX_QFAM;
        VkQueueFamilyProperties qps[MAX_QFAM];
        e->vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qps);
        int chosen_q = -1;
        for (uint32_t q = 0; q < qn; q++) {
            if (qps[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                chosen_q = (int)q;
                if (!(qps[q].queueFlags & VK_QUEUE_GRAPHICS_BIT)) break;
            }
        }
        if (chosen_q < 0) continue;
        VkPhysicalDeviceProperties props;
        e->vkGetPhysicalDeviceProperties(devs[i], &props);
        int rk = device_rank(props.deviceType);
        if (rk > best_rank) {
            best_rank = rk;
            best_pd = devs[i];
            best_qfam = (uint32_t)chosen_q;
            best_dot = has_dot;
            best_ts = (qps[chosen_q].timestampValidBits > 0) && (props.limits.timestampPeriod > 0.0f);
            best_props = props;
        }
    }
    if (!best_pd) {
        set_err(err, err_cap, "no Vulkan 1.2 GPU with FP16/INT8/BDA support");
        return false;
    }

    e->physical = best_pd;
    e->qfam = best_qfam;
    e->has_mixed_dot = best_dot;
    e->has_timestamps = best_ts;
    e->timestamp_period_ns = best_props.limits.timestampPeriod;
    snprintf(e->dev_name, sizeof(e->dev_name), "%s (Vulkan)", best_props.deviceName);
    e->vkGetPhysicalDeviceMemoryProperties(e->physical, &e->mem_props);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = e->qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *dot_ext = VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME;
    VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot_f = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
        .shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features v12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = e->has_mixed_dot ? &dot_f : NULL,
        .storageBuffer8BitAccess = VK_TRUE,
        .shaderFloat16 = VK_TRUE,
        .shaderInt8 = VK_TRUE,
        .scalarBlockLayout = VK_TRUE,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkPhysicalDeviceVulkan11Features v11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &v12,
        .storageBuffer16BitAccess = VK_TRUE,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &v11,
        .features = { .shaderInt64 = VK_TRUE },
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &f2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = e->has_mixed_dot ? 1u : 0u,
        .ppEnabledExtensionNames = e->has_mixed_dot ? &dot_ext : NULL,
    };
    r = e->vkCreateDevice(e->physical, &dci, NULL, &e->device);
    if (r != VK_SUCCESS) {
        set_err(err, err_cap, "vkCreateDevice failed (%d)", r);
        return false;
    }
    e->vkGetDeviceQueue(e->device, e->qfam, 0, &e->queue);

    VkPushConstantRange pcr = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = PUSH_BYTES,
    };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pcr,
    };
    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = e->qfam,
    };
    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    if (e->vkCreatePipelineLayout(e->device, &plci, NULL, &e->layout) != VK_SUCCESS ||
        e->vkCreateCommandPool(e->device, &cpci, NULL, &e->pool) != VK_SUCCESS ||
        e->vkCreateFence(e->device, &fci, NULL, &e->fence) != VK_SUCCESS) {
        set_err(err, err_cap, "failed creating Vulkan layout/pool/fence");
        return false;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = e->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (e->vkAllocateCommandBuffers(e->device, &cbai, &e->cmd) != VK_SUCCESS) {
        set_err(err, err_cap, "vkAllocateCommandBuffers failed");
        return false;
    }
    if (e->has_timestamps) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2,
        };
        if (e->vkCreateQueryPool(e->device, &qpci, NULL, &e->qpool) != VK_SUCCESS) {
            e->has_timestamps = false;
            e->qpool = VK_NULL_HANDLE;
        }
    }

    KernelSpec specs[P_COUNT];
    memcpy(specs, BASE_KERNELS, sizeof(specs));
    if (e->has_mixed_dot) {
        specs[P_CONV_HALO_N64] = (KernelSpec){ "conv2d_halo_n64_dot", CODE_conv2d_halo_n64_dot, sizeof(CODE_conv2d_halo_n64_dot) };
        specs[P_CONV_TILED] = (KernelSpec){ "conv2d_tiled_dot", CODE_conv2d_tiled_dot, sizeof(CODE_conv2d_tiled_dot) };
    }

    PipeBuild builds[P_COUNT];
    pthread_t threads[P_COUNT];
    bool spawned[P_COUNT];
    for (int i = 0; i < P_COUNT; i++) {
        builds[i] = (PipeBuild){ .eng = e, .idx = i, .spec = &specs[i], .res = VK_ERROR_UNKNOWN };
        spawned[i] = pthread_create(&threads[i], NULL, build_pipe_worker, &builds[i]) == 0;
        if (!spawned[i]) build_pipe_worker(&builds[i]);
    }
    const char *failed_name = NULL;
    VkResult failed_res = VK_SUCCESS;
    for (int i = 0; i < P_COUNT; i++) {
        if (spawned[i]) pthread_join(threads[i], NULL);
        if (builds[i].res != VK_SUCCESS) {
            failed_name = builds[i].spec->name;
            failed_res = builds[i].res;
        }
    }
    if (failed_name) {
        set_err(err, err_cap, "pipeline %s failed (%d)", failed_name, failed_res);
        return false;
    }
    return true;
}

typedef struct {
    uint8_t *dst;
    const uint8_t *src;
    size_t bytes;
} CopyPart;

static void *copy_part_fn(void *arg) {
    CopyPart *cp = (CopyPart *)arg;
    for (size_t at = 0; at < cp->bytes; at += COPY_CHUNK) {
        size_t n = cp->bytes - at < COPY_CHUNK ? cp->bytes - at : COPY_CHUNK;
        memcpy(cp->dst + at, cp->src + at, n);
        madvise((void *)(cp->src + at), n, MADV_DONTNEED);
    }
    return NULL;
}

static bool begin_cmd(struct RmbgMetalEngine *e, bool timed) {
    if (e->vkWaitForFences(e->device, 1, &e->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (e->vkBeginCommandBuffer(e->cmd, &bi) != VK_SUCCESS) return false;
    if (timed && e->has_timestamps && e->qpool) {
        e->vkCmdResetQueryPool(e->cmd, e->qpool, 0, 2);
        e->vkCmdWriteTimestamp(e->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, e->qpool, 0);
    }
    return true;
}

static void barrier_compute(struct RmbgMetalEngine *e) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    e->vkCmdPipelineBarrier(
        e->cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL
    );
}

static void barrier_xfer_to_compute(struct RmbgMetalEngine *e) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    e->vkCmdPipelineBarrier(
        e->cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL
    );
}

static void barrier_compute_to_xfer(struct RmbgMetalEngine *e) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    e->vkCmdPipelineBarrier(
        e->cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &mb, 0, NULL, 0, NULL
    );
}

static void barrier_xfer_to_host(struct RmbgMetalEngine *e) {
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    e->vkCmdPipelineBarrier(
        e->cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &mb, 0, NULL, 0, NULL
    );
}

static void copy_buf(struct RmbgMetalEngine *e, const VkBuf *src, const VkBuf *dst, uint64_t bytes) {
    VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = bytes };
    e->vkCmdCopyBuffer(e->cmd, src->buf, dst->buf, 1, &reg);
}

static void dispatch(struct RmbgMetalEngine *e, enum PipeId pid, const void *pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    e->vkCmdBindPipeline(e->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, e->pipelines[pid]);
    if (pc && pc_bytes > 0) {
        e->vkCmdPushConstants(e->cmd, e->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    e->vkCmdDispatch(e->cmd, gx, gy, gz);
}

static bool submit_wait(struct RmbgMetalEngine *e, bool timed, double t0_ms, float *out_gpu_ms) {
    if (timed && e->has_timestamps && e->qpool) {
        e->vkCmdWriteTimestamp(e->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->qpool, 1);
    }
    if (e->vkEndCommandBuffer(e->cmd) != VK_SUCCESS) return false;
    if (e->vkResetFences(e->device, 1, &e->fence) != VK_SUCCESS) return false;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &e->cmd,
    };
    if (e->vkQueueSubmit(e->queue, 1, &si, e->fence) != VK_SUCCESS) return false;
    if (e->vkWaitForFences(e->device, 1, &e->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    if (out_gpu_ms) {
        if (timed && e->has_timestamps && e->qpool) {
            uint64_t ts[2] = {0, 0};
            VkResult qr = e->vkGetQueryPoolResults(
                e->device, e->qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT
            );
            if (qr == VK_SUCCESS && ts[1] >= ts[0]) {
                *out_gpu_ms = (float)((double)(ts[1] - ts[0]) * (double)e->timestamp_period_ns * 1e-6);
            } else {
                *out_gpu_ms = (float)(now_ms() - t0_ms);
            }
        } else {
            *out_gpu_ms = (float)(now_ms() - t0_ms);
        }
    }
    return true;
}

static bool upload_weights(struct RmbgMetalEngine *e, const uint8_t *src, size_t len, char *err, size_t err_cap) {
    VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (alloc_buf(e, &e->weights, len, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hv, 0, true)) {
        CopyPart parts[COPIERS];
        pthread_t threads[COPIERS];
        bool ok[COPIERS];
        size_t each = align_up_u64((len + COPIERS - 1u) / COPIERS, RMBG_PAGE_SIZE);
        for (int i = 0; i < COPIERS; i++) {
            size_t at = (size_t)i * each;
            if (at > len) at = len;
            size_t n = (len - at < each) ? (len - at) : each;
            parts[i] = (CopyPart){ (uint8_t *)e->weights.mapped + at, src + at, n };
            ok[i] = (n > 0) && (pthread_create(&threads[i], NULL, copy_part_fn, &parts[i]) == 0);
            if (n > 0 && !ok[i]) copy_part_fn(&parts[i]);
        }
        for (int i = 0; i < COPIERS; i++) {
            if (ok[i]) pthread_join(threads[i], NULL);
        }
        return true;
    }

    if (!alloc_buf(e, &e->weights, len, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false)) {
        set_err(err, err_cap, "GPU out of memory for weights (%zu bytes)", len);
        return false;
    }
    VkBuf stage;
    uint64_t chunk = (len < COPY_CHUNK) ? align_up_u64(len, 4096u) : COPY_CHUNK;
    if (!alloc_buf(e, &stage, chunk, hv, 0, true)) {
        set_err(err, err_cap, "failed creating weights staging buffer");
        return false;
    }
    for (size_t at = 0; at < len; at += chunk) {
        size_t n = (len - at < chunk) ? (len - at) : chunk;
        memcpy(stage.mapped, src + at, n);
        madvise((void *)(src + at), n, MADV_DONTNEED);
        if (!begin_cmd(e, false)) {
            free_buf(e, &stage);
            set_err(err, err_cap, "staging begin failed");
            return false;
        }
        VkBufferCopy reg = { .srcOffset = 0, .dstOffset = at, .size = n };
        e->vkCmdCopyBuffer(e->cmd, stage.buf, e->weights.buf, 1, &reg);
        if (!submit_wait(e, false, 0.0, NULL)) {
            free_buf(e, &stage);
            set_err(err, err_cap, "staging copy failed");
            return false;
        }
    }
    free_buf(e, &stage);
    return true;
}

static uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

int32_t rmbg_metal_smoke_test(uint8_t *out_buf, size_t out_cap, float *out_sum) {
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)calloc(1, sizeof(*e));
    if (!e) return -1;
    char err[256] = {0};
    if (!init_vk(e, err, sizeof(err))) {
        destroy_vk(e);
        return -2;
    }
    if (out_buf && out_cap > 0) {
        size_t n = strlen(e->dev_name);
        if (n >= out_cap) n = out_cap - 1;
        memcpy(out_buf, e->dev_name, n);
        out_buf[n] = 0;
    }
    VkBuf ba, bb, bc;
    VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!alloc_buf(e, &ba, 4096, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true) ||
        !alloc_buf(e, &bb, 4096, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true) ||
        !alloc_buf(e, &bc, 4096, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true)) {
        free_buf(e, &ba); free_buf(e, &bb); free_buf(e, &bc);
        destroy_vk(e);
        return -3;
    }
    *(uint16_t *)ba.mapped = f32_to_f16_bits(1.5f);
    *(uint16_t *)bb.mapped = f32_to_f16_bits(2.25f);
    *(uint16_t *)bc.mapped = 0;
    PcSmoke pc = { ba.addr, bb.addr, bc.addr, 1u };
    bool ok = begin_cmd(e, false);
    if (ok) {
        dispatch(e, P_FP16_ADD, &pc, sizeof(pc), 1, 1, 1);
        barrier_compute_to_xfer(e);
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        e->vkCmdPipelineBarrier(e->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        ok = submit_wait(e, false, 0.0, NULL);
    }
    if (ok && out_sum) *out_sum = f16_bits_to_f32(*(uint16_t *)bc.mapped);
    free_buf(e, &ba); free_buf(e, &bb); free_buf(e, &bc);
    destroy_vk(e);
    return ok ? 0 : -4;
}

int32_t rmbg_metal_open(
    const uint8_t *weights_path_utf8,
    size_t path_len,
    uint64_t *out_handle,
    uint8_t *err_buf,
    size_t err_cap
) {
    if (!weights_path_utf8 || !out_handle) {
        set_err((char *)err_buf, err_cap, "null argument");
        return -1;
    }
    *out_handle = 0;
    char *path = (char *)malloc(path_len + 1);
    if (!path) {
        set_err((char *)err_buf, err_cap, "oom path");
        return -2;
    }
    memcpy(path, weights_path_utf8, path_len);
    path[path_len] = 0;
    int fd = open(path, O_RDONLY);
    free(path);
    if (fd < 0) {
        set_err((char *)err_buf, err_cap, "failed to open weights file");
        return -3;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 68) {
        close(fd);
        set_err((char *)err_buf, err_cap, "weights file too small or fstat failed");
        return -4;
    }
    size_t flen = (size_t)st.st_size;
    if ((flen % 4096u) != 0) {
        close(fd);
        set_err((char *)err_buf, err_cap, "weights file length not page-aligned");
        return -5;
    }
    void *map = mmap(NULL, flen, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        set_err((char *)err_buf, err_cap, "mmap failed");
        return -6;
    }

    const uint8_t *base = (const uint8_t *)map;
    RmbgHeader hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (memcmp(hdr.magic, RMBG_MAGIC, 8) != 0 || hdr.version != RMBG_VERSION) {
        munmap(map, flen); close(fd);
        set_err((char *)err_buf, err_cap, "bad .rmbg magic or version");
        return -7;
    }
    if (rmbg_crc32(base, 60) != hdr.header_crc32) {
        munmap(map, flen); close(fd);
        set_err((char *)err_buf, err_cap, "bad header CRC32");
        return -8;
    }
    uint64_t tables_end = 64ull + (uint64_t)hdr.num_slots * 16ull
        + (uint64_t)hdr.tensor_count * 96ull + (uint64_t)hdr.op_count * 64ull;
    if (tables_end + 4ull > flen) {
        munmap(map, flen); close(fd);
        set_err((char *)err_buf, err_cap, "truncated metadata tables");
        return -9;
    }
    uint32_t stored_tcrc = 0;
    memcpy(&stored_tcrc, base + tables_end, 4);
    if (rmbg_crc32(base + 64, (size_t)(tables_end - 64)) != stored_tcrc) {
        munmap(map, flen); close(fd);
        set_err((char *)err_buf, err_cap, "bad tables CRC32");
        return -10;
    }
    uint64_t data_start = align_up_u64(tables_end + 4ull, RMBG_PAGE_SIZE);
    if (data_start > flen || hdr.op_count == 0 || hdr.num_slots == 0) {
        munmap(map, flen); close(fd);
        set_err((char *)err_buf, err_cap, "invalid data_start or empty graph");
        return -11;
    }

    const RmbgSlotDesc *slots_p = (const RmbgSlotDesc *)(base + 64);
    const RmbgTensorDesc *tensors_p = (const RmbgTensorDesc *)(base + 64 + (size_t)hdr.num_slots * 16);
    const RmbgOpDesc *ops_p = (const RmbgOpDesc *)(base + 64 + (size_t)hdr.num_slots * 16 + (size_t)hdr.tensor_count * 96);
    for (uint32_t i = 0; i < hdr.tensor_count; i++) {
        uint64_t off = tensors_p[i].offset;
        uint64_t nb = tensors_p[i].nbytes;
        if (off < data_start || (off % RMBG_TENSOR_ALIGN) != 0 || off + nb > flen) {
            munmap(map, flen); close(fd);
            set_err((char *)err_buf, err_cap, "tensor offset out of bounds or unaligned");
            return -12;
        }
    }

    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)calloc(1, sizeof(*e));
    if (!e) {
        munmap(map, flen); close(fd);
        set_err((char *)err_buf, err_cap, "oom engine");
        return -13;
    }
    char err[512] = {0};
    if (!init_vk(e, err, sizeof(err))) {
        set_err((char *)err_buf, err_cap, "%s", err);
        destroy_vk(e);
        munmap(map, flen); close(fd);
        return -14;
    }

    e->header = hdr;
    e->slots = (RmbgSlotDesc *)malloc((size_t)hdr.num_slots * sizeof(RmbgSlotDesc));
    e->tensors = (RmbgTensorDesc *)malloc((size_t)hdr.tensor_count * sizeof(RmbgTensorDesc));
    e->ops = (RmbgOpDesc *)malloc((size_t)hdr.op_count * sizeof(RmbgOpDesc));
    memcpy(e->slots, slots_p, (size_t)hdr.num_slots * sizeof(RmbgSlotDesc));
    memcpy(e->tensors, tensors_p, (size_t)hdr.tensor_count * sizeof(RmbgTensorDesc));
    memcpy(e->ops, ops_p, (size_t)hdr.op_count * sizeof(RmbgOpDesc));
    e->final_slot = e->ops[hdr.op_count - 1].out_slot;

    bool up_ok = upload_weights(e, base, flen, err, sizeof(err));
    munmap(map, flen);
    close(fd);
    if (!up_ok) {
        set_err((char *)err_buf, err_cap, "%s", err);
        destroy_vk(e);
        return -15;
    }

    e->slot_bufs = (VkBuf *)calloc(hdr.num_slots, sizeof(VkBuf));
    if (!e->slot_bufs) {
        set_err((char *)err_buf, err_cap, "oom slot table");
        destroy_vk(e);
        return -16;
    }
    uint64_t arena = 0;
    for (uint32_t i = 0; i < hdr.num_slots; i++) {
        uint64_t sz = align_up_u64(e->slots[i].max_bytes, 64u);
        if (!alloc_buf(e, &e->slot_bufs[i], sz, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false)) {
            set_err((char *)err_buf, err_cap, "slot buffer alloc failed");
            destroy_vk(e);
            return -17;
        }
        arena += sz;
    }
    e->arena_bytes = arena;

    if (!alloc_buf(e, &e->minmax_buf, 16, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false) ||
        !ensure_host_buf(e, &e->stats_host, 16)) {
        set_err((char *)err_buf, err_cap, "utility buffer alloc failed");
        destroy_vk(e);
        return -18;
    }

    *out_handle = (uint64_t)(uintptr_t)e;
    return 0;
}

void rmbg_metal_close(uint64_t handle) {
    if (!handle) return;
    destroy_vk((struct RmbgMetalEngine *)(uintptr_t)handle);
}

int32_t rmbg_metal_device_name(uint64_t handle, uint8_t *out_buf, size_t out_cap) {
    if (!handle || !out_buf || out_cap == 0) return -1;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    size_t len = strlen(e->dev_name);
    if (len >= out_cap) len = out_cap - 1;
    memcpy(out_buf, e->dev_name, len);
    out_buf[len] = 0;
    return (int32_t)len;
}

int32_t rmbg_metal_info(uint64_t handle, uint32_t *out_meta5, uint64_t *out_bytes2) {
    if (!handle) return -1;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    if (out_meta5) {
        out_meta5[0] = e->header.input_w;
        out_meta5[1] = e->header.input_h;
        out_meta5[2] = e->header.op_count;
        out_meta5[3] = e->header.tensor_count;
        out_meta5[4] = e->header.num_slots;
    }
    if (out_bytes2) {
        out_bytes2[0] = e->weights.size;
        out_bytes2[1] = e->arena_bytes;
    }
    return 0;
}

int32_t rmbg_metal_last_error(uint64_t handle, uint8_t *out_buf, size_t out_cap) {
    if (!handle || !out_buf || out_cap == 0) return 0;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    size_t len = strlen(e->last_err);
    if (len >= out_cap) len = out_cap - 1;
    memcpy(out_buf, e->last_err, len);
    out_buf[len] = 0;
    return (int32_t)len;
}

// Records the low-res edge refinement. Leaves the filtered coefficients at refine_dev offset 0
// and the gate after them. refine_dev must hold 40 bytes per prob pixel.
static void record_refine(
    struct RmbgMetalEngine *e, uint64_t prob_addr, uint32_t prob_w, uint32_t prob_h,
    uint32_t src_w, uint32_t src_h, uint32_t src_ch, float max_px_inv, uint32_t stretch,
    uint64_t *out_ab, uint64_t *out_gate
) {
    uint64_t n = (uint64_t)prob_w * prob_h;
    uint64_t low = e->refine_dev.addr, q = low + n * 16u, ab = q + n * 8u;
    uint32_t gx = div_up(prob_w, 16u), gy = div_up(prob_h, 16u);

    PcRefineDown dp = {
        .prob = prob_addr, .mm = e->minmax_buf.addr, .src = e->src_dev.addr, .low = low,
        .prob_w = prob_w, .prob_h = prob_h, .src_w = src_w, .src_h = src_h, .src_ch = src_ch,
        .stretch = stretch, .max_px_inv = max_px_inv,
    };
    barrier_compute(e);
    dispatch(e, P_REFINE_DOWN, &dp, sizeof(dp), gx, gy, 1u);
    PcRefineStep cp = { low, q, prob_w, prob_h };
    barrier_compute(e);
    dispatch(e, P_REFINE_COLOR, &cp, sizeof(cp), gx, gy, 1u);
    PcRefineFit fp = { low, q, ab, prob_w, prob_h };
    barrier_compute(e);
    dispatch(e, P_REFINE_FIT, &fp, sizeof(fp), gx, gy, 1u);
    PcRefineStep mp = { ab, low, prob_w, prob_h };
    barrier_compute(e);
    dispatch(e, P_REFINE_MEAN, &mp, sizeof(mp), gx, gy, 1u);
    *out_ab = low;
    *out_gate = q;
}

// The decontamination pyramid: level 0 is a quarter of the frame, each next one half of that,
// down to 1x1, at 32 bytes per texel. decon_dev holds them back to back.
#define DECON_MAX_LEVELS 32
typedef struct {
    int count;
    uint32_t w[DECON_MAX_LEVELS], h[DECON_MAX_LEVELS];
    uint64_t off[DECON_MAX_LEVELS], bytes;
} DeconLevels;

static DeconLevels decon_levels(uint32_t src_w, uint32_t src_h) {
    DeconLevels l = {0};
    uint32_t w = div_up(src_w, 4u), h = div_up(src_h, 4u);
    for (;;) {
        l.w[l.count] = w;
        l.h[l.count] = h;
        l.off[l.count++] = l.bytes;
        l.bytes += (uint64_t)w * h * 32u;
        if ((w == 1u && h == 1u) || l.count == DECON_MAX_LEVELS) return l;
        w = div_up(w, 2u);
        h = div_up(h, 2u);
    }
}

// The level whose texels are about 1/24 of the long side. Its weights say how much
// near-solid foreground is around.
static int decon_near_level(const DeconLevels *l, uint32_t src_w, uint32_t src_h) {
    uint32_t long_side = src_w > src_h ? src_w : src_h;
    int i = 0;
    while (i + 1 < l->count && (8ull << i) * 24u <= long_side) i++;
    return i;
}

static void decon_apply_args(const struct RmbgMetalEngine *e, const DeconLevels *l, PcApplyComp *ac) {
    int n = decon_near_level(l, ac->dst_w, ac->dst_h);
    ac->level = e->decon_dev.addr;
    ac->lw = l->w[0];
    ac->lh = l->h[0];
    ac->near = e->decon_dev.addr + l->off[n];
    ac->nw = l->w[n];
    ac->nh = l->h[n];
    ac->near_px = 4u << n;
}

// Leaves the filled finest level at decon_dev offset 0.
static void record_decontaminate(struct RmbgMetalEngine *e, const DeconLevels *l, uint32_t src_w, uint32_t src_h, uint32_t src_ch) {
    uint64_t base = e->decon_dev.addr;
    PcDeconSeed sp = { e->out_alpha_dev.addr, e->src_dev.addr, base, src_w, src_h, src_ch, l->w[0], l->h[0] };
    barrier_compute(e);
    dispatch(e, P_DECON_SEED, &sp, sizeof(sp), div_up(l->w[0], 16u), div_up(l->h[0], 16u), 1u);
    for (int i = 1; i < l->count; i++) {
        PcDeconStep rp = { base + l->off[i - 1], base + l->off[i], l->w[i - 1], l->h[i - 1], l->w[i], l->h[i] };
        barrier_compute(e);
        dispatch(e, P_DECON_REDUCE, &rp, sizeof(rp), div_up(l->w[i], 16u), div_up(l->h[i], 16u), 1u);
    }
    for (int i = l->count - 2; i >= 0; i--) {
        PcDeconStep fp = { base + l->off[i + 1], base + l->off[i], l->w[i + 1], l->h[i + 1], l->w[i], l->h[i] };
        barrier_compute(e);
        dispatch(e, P_DECON_FILL, &fp, sizeof(fp), div_up(l->w[i], 16u), div_up(l->h[i], 16u), 1u);
    }
}

// Drops the keyframe and the previous frame; the next frame must be a keyframe.
static void temporal_forget(struct RmbgMetalEngine *e) {
    e->has_keyframe = e->has_q_prev = e->has_field = e->has_smooth_prev = e->diff_ready = 0;
}

static bool temporal_ensure(struct RmbgMetalEngine *e, uint32_t w, uint32_t h, uint32_t ch) {
    if (e->t_w != w || e->t_h != h || e->t_ch != ch) {
        temporal_forget(e);
        e->t_w = w; e->t_h = h; e->t_ch = ch;
    }
    uint64_t q_bytes = (uint64_t)(w / 4u + 1u) * (uint64_t)(h / 4u + 1u) * 4u;
    uint64_t block_bytes = (uint64_t)div_up(w, 16u) * (uint64_t)div_up(h, 16u) * 16u;
    if (!ensure_dev_buf(e, &e->q_cur, q_bytes) || !ensure_dev_buf(e, &e->q_prev, q_bytes) ||
        !ensure_dev_buf(e, &e->motion_dev, block_bytes) || !ensure_dev_buf(e, &e->field_cur, block_bytes) ||
        !ensure_dev_buf(e, &e->field_prev, block_bytes)) {
        return false;
    }
    if (e->smooth_cut > 0.0f &&
        (!ensure_dev_buf(e, &e->prev_src_dev, (uint64_t)w * h * ch) ||
         !ensure_dev_buf(e, &e->prev_alpha_dev, (uint64_t)w * h))) {
        return false;
    }
    return true;
}

static uint32_t quarter(uint32_t v) { return v >= 4u ? v / 4u : 1u; }

// Quarter-res luma of src_dev, then its motion against the previous frame if there is one.
static void temporal_motion(struct RmbgMetalEngine *e) {
    uint32_t qw = quarter(e->t_w), qh = quarter(e->t_h);
    uint32_t bw = div_up(e->t_w, 16u), bh = div_up(e->t_h, 16u);
    PcLuma lp = { e->src_dev.addr, e->q_cur.addr, e->t_w, e->t_h, e->t_ch, qw, qh };
    dispatch(e, P_LUMA, &lp, sizeof(lp), div_up(qw, 16u), div_up(qh, 16u), 1u);
    barrier_compute(e);
    if (!e->has_q_prev) return;
    PcMotion mp = { e->q_cur.addr, e->q_prev.addr, e->motion_dev.addr, qw, qh, bw, bh };
    dispatch(e, P_MOTION, &mp, sizeof(mp), bw, bh, 1u);
    barrier_compute(e);
}

static void temporal_stats(struct RmbgMetalEngine *e, const VkBuf *field) {
    PcStats sp = { field->addr, e->stats_host.addr, div_up(e->t_w, 16u) * div_up(e->t_h, 16u) };
    dispatch(e, P_STATS, &sp, sizeof(sp), 1u, 1u, 1u);
    barrier_compute(e);
}

// Filters out_alpha_dev in place. Needs temporal_motion() earlier in the same frame.
static void temporal_smooth(struct RmbgMetalEngine *e) {
    if (e->smooth_cut <= 0.0f || !e->has_smooth_prev) return;
    temporal_stats(e, &e->motion_dev);
    PcSmooth sp = {
        e->src_dev.addr, e->prev_src_dev.addr, e->prev_alpha_dev.addr, e->out_alpha_dev.addr,
        e->motion_dev.addr, e->stats_host.addr,
        e->t_w, e->t_h, e->t_ch, div_up(e->t_w, 16u), div_up(e->t_h, 16u), e->smooth_cut,
    };
    dispatch(e, P_SMOOTH, &sp, sizeof(sp), div_up(e->t_w, 16u), div_up(e->t_h, 16u), 1u);
    barrier_compute(e);
}

// Makes the current frame the previous one. Records transfers between two compute barriers.
static void temporal_advance(struct RmbgMetalEngine *e, bool keyframe, bool warped) {
    size_t pix = (size_t)e->t_w * (size_t)e->t_h;
    size_t src_bytes = pix * e->t_ch;
    barrier_compute_to_xfer(e);
    copy_buf(e, &e->q_cur, &e->q_prev, (uint64_t)quarter(e->t_w) * quarter(e->t_h) * 4u);
    e->has_q_prev = 1;
    if (keyframe) {
        copy_buf(e, &e->src_dev, &e->key_src_dev, src_bytes);
        copy_buf(e, &e->out_alpha_dev, &e->key_alpha_dev, pix);
        e->has_field = 0;
    }
    if (warped) {
        copy_buf(e, &e->field_cur, &e->field_prev, (uint64_t)div_up(e->t_w, 16u) * div_up(e->t_h, 16u) * 16u);
        e->has_field = 1;
    }
    if (e->smooth_cut > 0.0f) {
        copy_buf(e, &e->src_dev, &e->prev_src_dev, src_bytes);
        copy_buf(e, &e->out_alpha_dev, &e->prev_alpha_dev, pix);
        e->has_smooth_prev = 1;
    }
    e->diff_ready = 0;
    barrier_xfer_to_compute(e);
}

int32_t rmbg_metal_video_set_smooth(uint64_t handle, float cut_thresh) {
    if (!handle) return -1;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    e->smooth_cut = cut_thresh;
    temporal_forget(e);
    return 0;
}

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
) {
    if (!handle || !src_pixels || src_w == 0 || src_h == 0 || (src_ch != 3 && src_ch != 4)) return -1;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    e->last_err[0] = 0;

    size_t src_bytes = (size_t)src_w * (size_t)src_h * (size_t)src_ch;
    size_t pix_count = (size_t)src_w * (size_t)src_h;
    size_t rgba_bytes = pix_count * 4u;
    if (out_rgba_cap == 0) out_rgba = NULL;
    else if (out_rgba && out_rgba_cap < rgba_bytes) return -20;
    if (out_alpha_cap == 0) out_alpha = NULL;
    else if (out_alpha && out_alpha_cap < pix_count) return -21;
    if (rmbg_bad_composite_args(src_w, src_h, e->header.input_w, bg_mode, bg_rgba, bg_w, bg_h, feather_radius, out_rgba)) return -1;

    uint32_t supplied = (effect_flags & RMBG_EFFECT_SUPPLIED_MASK) != 0u ? 1u : 0u;
    if (supplied && !out_alpha) return -24;
    if (supplied && save_as_keyframe) return -1;

    uint32_t do_decon = ((effect_flags & RMBG_EFFECT_DECONTAMINATE) != 0u && out_rgba != NULL) ? 1u : 0u;
    uint32_t smooth = e->smooth_cut > 0.0f ? 1u : 0u;
    uint32_t temporal = (!supplied && (save_as_keyframe != 0u || smooth != 0u)) ? 1u : 0u;
    uint32_t need_post_comp = (feather_radius > 0u || do_decon != 0u || smooth != 0u || supplied) ? 1u : 0u;
    uint32_t need_alpha = (out_alpha != NULL || need_post_comp != 0u || save_as_keyframe != 0u) ? 1u : 0u;
    uint32_t need_rgba_now = (out_rgba != NULL && need_post_comp == 0u) ? 1u : 0u;

    size_t bg_bytes = (bg_mode == RMBG_BG_IMAGE_RGBA && bg_rgba && bg_w > 0 && bg_h > 0)
        ? ((size_t)bg_w * (size_t)bg_h * 4u)
        : 0u;
    size_t ltmp_bytes = (size_t)src_h * (size_t)e->header.input_w * 8u;
    uint32_t do_refine = (!supplied && (effect_flags & RMBG_EFFECT_REFINE_EDGES) != 0u) ? 1u : 0u;

    if (!ensure_host_buf(e, &e->src_host, src_bytes) ||
        !ensure_dev_buf(e, &e->src_dev, src_bytes) ||
        !ensure_host_buf(e, &e->bg_host, bg_bytes > 0 ? bg_bytes : 16) ||
        !ensure_dev_buf(e, &e->bg_dev, bg_bytes > 0 ? bg_bytes : 16) ||
        !ensure_dev_buf(e, &e->out_rgba_dev, out_rgba ? rgba_bytes : 16) ||
        !ensure_host_buf(e, &e->out_rgba_host, out_rgba ? rgba_bytes : 16) ||
        !ensure_dev_buf(e, &e->out_alpha_dev, need_alpha ? pix_count : 16) ||
        !ensure_host_buf(e, &e->out_alpha_host, out_alpha ? pix_count : 16) ||
        !ensure_dev_buf(e, &e->lanczos_tmp_dev, ltmp_bytes)) {
        set_err(e->last_err, sizeof(e->last_err), "failed allocating inference buffers");
        return -2;
    }
    if (feather_radius > 0u && !ensure_dev_buf(e, &e->tmp_alpha_dev, pix_count)) return -3;
    if (do_refine && !ensure_dev_buf(e, &e->refine_dev, (uint64_t)e->header.input_w * e->header.input_h * 40u)) {
        set_err(e->last_err, sizeof(e->last_err), "failed allocating edge refinement buffer");
        return -2;
    }
    if (bg_mode == RMBG_BG_BLUR_SOURCE && out_rgba != NULL) {
        if (!ensure_dev_buf(e, &e->blur_tmp_dev, rgba_bytes) ||
            !ensure_dev_buf(e, &e->blur_dst_dev, rgba_bytes)) {
            return -23;
        }
    }
    DeconLevels decon = decon_levels(src_w, src_h);
    if (do_decon && !ensure_dev_buf(e, &e->decon_dev, decon.bytes)) {
        set_err(e->last_err, sizeof(e->last_err), "failed allocating decontamination buffer");
        return -2;
    }
    if (save_as_keyframe) {
        e->has_keyframe = 0;
        if (!ensure_dev_buf(e, &e->key_src_dev, src_bytes) ||
            !ensure_dev_buf(e, &e->key_alpha_dev, pix_count)) {
            return -5;
        }
    }
    if (temporal && !temporal_ensure(e, src_w, src_h, src_ch)) return -5;

    memcpy(e->src_host.mapped, src_pixels, src_bytes);
    if (bg_bytes > 0) memcpy(e->bg_host.mapped, bg_rgba, bg_bytes);
    if (supplied) memcpy(e->out_alpha_host.mapped, out_alpha, pix_count);

    uint8_t max_px = 0;
    for (size_t i = 0; i < src_bytes; i++) {
        if (src_ch == 4 && (i & 3u) == 3u) continue;
        if (src_pixels[i] > max_px) max_px = src_pixels[i];
        if (max_px == 255) break;
    }
    float max_px_inv = (max_px > 0) ? (1.0f / (float)max_px) : 0.0f;

    double t0 = now_ms();
    if (!begin_cmd(e, true)) return -6;
    copy_buf(e, &e->src_host, &e->src_dev, src_bytes);
    if (bg_bytes > 0) copy_buf(e, &e->bg_host, &e->bg_dev, bg_bytes);
    if (supplied) copy_buf(e, &e->out_alpha_host, &e->out_alpha_dev, pix_count);
    barrier_xfer_to_compute(e);

    // 1. Separable Lanczos-3 preprocess
    PcPreprocess pp = {
        .src = e->src_dev.addr,
        .dst = e->lanczos_tmp_dev.addr,
        .src_w = src_w, .src_h = src_h, .src_ch = src_ch,
        .dst_w = e->header.input_w, .dst_h = e->header.input_h,
        .mean0 = e->header.norm_mean[0], .mean1 = e->header.norm_mean[1], .mean2 = e->header.norm_mean[2],
        .std0 = e->header.norm_std[0], .std1 = e->header.norm_std[1], .std2 = e->header.norm_std[2],
        .max_px_inv = max_px_inv,
    };
    if (!supplied) {
        dispatch(e, P_LANCZOS_H, &pp, sizeof(pp), div_up(pp.dst_w, 16u), div_up(src_h, 16u), 1u);
        barrier_compute(e);
        pp.src = e->lanczos_tmp_dev.addr;
        pp.dst = e->slot_bufs[0].addr;
        dispatch(e, P_LANCZOS_V, &pp, sizeof(pp), div_up(pp.dst_w, 16u), div_up(pp.dst_h, 16u), 1u);
    }

    // 2. Graph ops
    for (uint32_t i = 0; i < (supplied ? 0u : e->header.op_count); i++) {
        const RmbgOpDesc *op = &e->ops[i];
        barrier_compute(e);
        if (op->op_type == OP_CONV2D) {
            const RmbgTensorDesc *wt = &e->tensors[op->w_tensor];
            const RmbgTensorDesc *bt = &e->tensors[op->b_tensor];
            PcConv cp = {
                .x = e->slot_bufs[op->in0_slot].addr,
                .w = e->weights.addr + wt->offset,
                .b = e->weights.addr + bt->offset,
                .out_p = e->slot_bufs[op->out_slot].addr,
                .h_in = op->h_in, .w_in = op->w_in, .c_in = op->c_in,
                .h_out = op->h_out, .w_out = op->w_out, .c_out = op->c_out,
                .kh = op->kh, .kw = op->kw, .sh = op->sh, .sw = op->sw,
                .ph = op->ph, .pw = op->pw, .dh = op->dh, .dw = op->dw,
                .n_pad = (op->flags & (FLAG_CONV_IN_4CH | FLAG_CONV_OUT_1CH)) ? op->c_out : wt->dims[1],
                .fuse_relu = (op->flags & FLAG_FUSE_RELU) ? 1u : 0u,
            };
            if (op->flags & FLAG_CONV_IN_4CH) {
                dispatch(e, P_CONV_IN, &cp, sizeof(cp), div_up(op->c_out >> 2u, 16u), div_up(op->w_out, 4u), div_up(op->h_out, 4u));
            } else if (op->flags & FLAG_CONV_OUT_1CH) {
                dispatch(e, P_CONV_OUT1, &cp, sizeof(cp), div_up(op->w_out, 16u), div_up(op->h_out, 16u), 1u);
            } else if (op->kh == 3 && op->kw == 3 && op->sh == 1 && op->sw == 1 &&
                       op->dh == 1 && op->dw == 1 && op->ph == 1 && op->pw == 1 &&
                       (op->c_out & 63u) == 0u && (op->c_in & 15u) == 0u) {
                dispatch(e, P_CONV_HALO_N64, &cp, sizeof(cp), op->c_out >> 6u, div_up(op->w_out, 8u), div_up(op->h_out, 8u));
            } else {
                uint32_t M = (uint32_t)op->h_out * (uint32_t)op->w_out;
                dispatch(e, P_CONV_TILED, &cp, sizeof(cp), div_up(op->c_out, 64u), div_up(M, 64u), 1u);
            }
        } else if (op->op_type == OP_MAXPOOL2D) {
            PcUnary up = {
                .x = e->slot_bufs[op->in0_slot].addr,
                .out_p = e->slot_bufs[op->out_slot].addr,
                .h_in = op->h_in, .w_in = op->w_in, .c_in = op->c_in,
                .h_out = op->h_out, .w_out = op->w_out, .c_in1 = 0u, .mode_flags = op->flags,
            };
            uint32_t c4 = op->c_in >> 2u;
            dispatch(e, P_MAXPOOL, &up, sizeof(up), div_up(c4, 16u), div_up(op->w_out, 4u), div_up(op->h_out, 4u));
        } else if (op->op_type == OP_UPSAMPLE_BILINEAR) {
            PcUnary up = {
                .x = e->slot_bufs[op->in0_slot].addr,
                .out_p = e->slot_bufs[op->out_slot].addr,
                .h_in = op->h_in, .w_in = op->w_in, .c_in = op->c_in,
                .h_out = op->h_out, .w_out = op->w_out, .c_in1 = 0u, .mode_flags = op->flags,
            };
            if ((op->c_in & 3u) == 0u) {
                uint32_t c4 = op->c_in >> 2u;
                dispatch(e, P_UPSAMPLE_V4, &up, sizeof(up), div_up(c4, 16u), div_up(op->w_out, 4u), div_up(op->h_out, 4u));
            } else {
                dispatch(e, P_UPSAMPLE_S, &up, sizeof(up), op->c_in, div_up(op->w_out, 16u), div_up(op->h_out, 16u));
            }
        } else if (op->op_type == OP_CONCAT) {
            PcBinary bp = {
                .a = e->slot_bufs[op->in0_slot].addr,
                .b = e->slot_bufs[op->in1_slot].addr,
                .out_p = e->slot_bufs[op->out_slot].addr,
                .h_in = op->h_in, .w_in = op->w_in, .c_in = op->c_in,
                .h_out = op->h_out, .w_out = op->w_out, .c_in1 = op->in1_c, .mode_flags = op->flags,
            };
            uint32_t co4 = op->c_out >> 2u;
            uint32_t M = (uint32_t)op->h_out * (uint32_t)op->w_out;
            dispatch(e, P_CONCAT, &bp, sizeof(bp), div_up(co4, 32u), div_up(M, 8u), 1u);
        } else if (op->op_type == OP_ADD) {
            PcBinary bp = {
                .a = e->slot_bufs[op->in0_slot].addr,
                .b = e->slot_bufs[op->in1_slot].addr,
                .out_p = e->slot_bufs[op->out_slot].addr,
                .h_in = op->h_in, .w_in = op->w_in, .c_in = op->c_in,
                .h_out = op->h_out, .w_out = op->w_out, .c_in1 = 0u, .mode_flags = op->flags,
            };
            uint32_t total = ((uint32_t)op->h_out * (uint32_t)op->w_out * (uint32_t)op->c_in) >> 2u;
            dispatch(e, P_ADD, &bp, sizeof(bp), div_up(total, 256u), 1u, 1u);
        } else if (op->op_type == OP_SIGMOID) {
            uint32_t count = (uint32_t)op->h_out * (uint32_t)op->w_out * (uint32_t)op->c_out;
            PcResetMm rm = { e->minmax_buf.addr };
            dispatch(e, P_RESET_MM, &rm, sizeof(rm), 1u, 1u, 1u);
            barrier_compute(e);
            PcSigmoid sg = { e->slot_bufs[op->in0_slot].addr, e->slot_bufs[op->out_slot].addr, e->minmax_buf.addr, count };
            dispatch(e, P_SIGMOID_MM, &sg, sizeof(sg), div_up(count, 256u), 1u, 1u);
        }
    }

    // 3. Optional background bokeh blur
    uint32_t eff_bg_mode = bg_mode;
    uint32_t eff_bg_w = bg_w, eff_bg_h = bg_h;
    uint64_t bg_addr = e->bg_dev.addr;
    if (bg_mode == RMBG_BG_BLUR_SOURCE && out_rgba != NULL) {
        uint32_t br = bg_rgb_packed;
        if (br < 1u) br = 1u;
        if (br > 64u) br = 64u;
        PcBlur bp = { e->src_dev.addr, e->blur_tmp_dev.addr, src_w, src_h, src_ch, br };
        barrier_compute(e);
        dispatch(e, P_BLUR_H, &bp, sizeof(bp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
        barrier_compute(e);
        bp.src = e->blur_tmp_dev.addr;
        bp.tmp = e->blur_dst_dev.addr;
        dispatch(e, P_BLUR_V, &bp, sizeof(bp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
        eff_bg_mode = RMBG_BG_IMAGE_RGBA;
        eff_bg_w = src_w;
        eff_bg_h = src_h;
        bg_addr = e->blur_dst_dev.addr;
    }

    // 4. Stretch + composite
    uint64_t refine_ab = 0, refine_gate = 0;
    if (do_refine) {
        record_refine(e, e->slot_bufs[e->final_slot].addr, e->header.input_w, e->header.input_h,
                      src_w, src_h, src_ch, max_px_inv, 1u, &refine_ab, &refine_gate);
    }
    barrier_compute(e);
    PcComposite cmp = {
        .prob = e->slot_bufs[e->final_slot].addr,
        .mm = e->minmax_buf.addr,
        .src = e->src_dev.addr,
        .bg = bg_addr,
        .out_rgba = e->out_rgba_dev.addr,
        .out_alpha = e->out_alpha_dev.addr,
        .prob_w = e->header.input_w, .prob_h = e->header.input_h,
        .dst_w = src_w, .dst_h = src_h, .src_ch = src_ch,
        .bg_mode = eff_bg_mode, .bg_rgb = bg_rgb_packed,
        .bg_w = eff_bg_w, .bg_h = eff_bg_h,
        .write_rgba = need_rgba_now, .write_alpha = need_alpha, .stretch = 1u,
    };
    if (do_refine) {
        PcCompositeRefine rc = { cmp, refine_ab, refine_gate, max_px_inv };
        dispatch(e, P_COMPOSITE_REFINE, &rc, sizeof(rc), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    } else if (!supplied) {
        dispatch(e, P_COMPOSITE, &cmp, sizeof(cmp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    }

    // Before feathering, so warped and smoothed frames are not feathered twice.
    if (temporal) {
        barrier_compute(e);
        temporal_motion(e);
        temporal_smooth(e);
        temporal_advance(e, save_as_keyframe != 0u, false);
    }

    // Before feathering: the unfeathered alpha says which pixels are pure.
    if (do_decon) record_decontaminate(e, &decon, src_w, src_h, src_ch);

    if (feather_radius > 0u) {
        PcFeather fp = { e->out_alpha_dev.addr, e->tmp_alpha_dev.addr, src_w, src_h, feather_radius };
        barrier_compute(e);
        dispatch(e, P_FEATHER_H, &fp, sizeof(fp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
        barrier_compute(e);
        fp.in_a = e->tmp_alpha_dev.addr;
        fp.out_a = e->out_alpha_dev.addr;
        dispatch(e, P_FEATHER_V, &fp, sizeof(fp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    }

    if (need_post_comp && out_rgba) {
        barrier_compute(e);
        PcApplyComp ac = {
            .alpha = e->out_alpha_dev.addr,
            .src = e->src_dev.addr,
            .bg = bg_addr,
            .out_rgba = e->out_rgba_dev.addr,
            .prob_w = e->header.input_w, .prob_h = e->header.input_h,
            .dst_w = src_w, .dst_h = src_h, .src_ch = src_ch,
            .bg_mode = eff_bg_mode, .bg_rgb = bg_rgb_packed,
            .bg_w = eff_bg_w, .bg_h = eff_bg_h,
            .write_rgba = 1u, .write_alpha = 0u, .stretch = do_decon,
        };
        if (do_decon) decon_apply_args(e, &decon, &ac);
        dispatch(e, P_APPLY_COMP, &ac, sizeof(ac), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    }

    if (out_rgba || out_alpha) {
        barrier_compute_to_xfer(e);
        if (out_rgba) copy_buf(e, &e->out_rgba_dev, &e->out_rgba_host, rgba_bytes);
        if (out_alpha) copy_buf(e, &e->out_alpha_dev, &e->out_alpha_host, pix_count);
        barrier_xfer_to_host(e);
    }

    if (!submit_wait(e, true, t0, out_gpu_ms)) {
        temporal_forget(e);
        set_err(e->last_err, sizeof(e->last_err), "Vulkan execution failed");
        return -6;
    }
    if (save_as_keyframe) {
        e->key_w = src_w; e->key_h = src_h; e->key_ch = src_ch;
        e->has_keyframe = 1;
    }
    if (out_rgba) memcpy(out_rgba, e->out_rgba_host.mapped, rgba_bytes);
    if (out_alpha) memcpy(out_alpha, e->out_alpha_host.mapped, pix_count);
    return 0;
}

int32_t rmbg_metal_video_diff(
    uint64_t handle,
    const uint8_t *src_pixels,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_ch,
    float *out_stats4,
    float *out_gpu_ms
) {
    if (!handle || !src_pixels || !out_stats4) return -1;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    if (!e->has_keyframe || e->key_w != src_w || e->key_h != src_h || e->key_ch != src_ch) return -2;

    size_t src_bytes = (size_t)src_w * (size_t)src_h * (size_t)src_ch;
    if (!ensure_host_buf(e, &e->src_host, src_bytes) ||
        !ensure_dev_buf(e, &e->src_dev, src_bytes) ||
        !temporal_ensure(e, src_w, src_h, src_ch)) {
        return -3;
    }
    if (!e->has_q_prev) return -2;
    memcpy(e->src_host.mapped, src_pixels, src_bytes);

    double t0 = now_ms();
    if (!begin_cmd(e, true)) return -4;
    copy_buf(e, &e->src_host, &e->src_dev, src_bytes);
    barrier_xfer_to_compute(e);
    temporal_motion(e);
    PcCompose cp = {
        e->src_dev.addr, e->key_src_dev.addr, e->key_alpha_dev.addr,
        e->motion_dev.addr, e->field_prev.addr, e->field_cur.addr,
        src_w, src_h, src_ch, div_up(src_w, 16u), div_up(src_h, 16u), (uint32_t)e->has_field,
    };
    dispatch(e, P_COMPOSE, &cp, sizeof(cp), div_up(cp.bw, 8u), div_up(cp.bh, 8u), 1u);
    barrier_compute(e);
    temporal_stats(e, &e->field_cur);
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    e->vkCmdPipelineBarrier(e->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (!submit_wait(e, true, t0, out_gpu_ms)) {
        temporal_forget(e);
        return -4;
    }
    e->diff_ready = 1;
    memcpy(out_stats4, e->stats_host.mapped, 4u * sizeof(float));
    return 0;
}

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
) {
    if (!handle || !src_pixels) return -1;
    struct RmbgMetalEngine *e = (struct RmbgMetalEngine *)(uintptr_t)handle;
    if (!e->has_keyframe || e->key_w != src_w || e->key_h != src_h || e->key_ch != src_ch) return -2;
    if (!e->diff_ready) return -2;

    size_t src_bytes = (size_t)src_w * (size_t)src_h * (size_t)src_ch;
    size_t pix_count = (size_t)src_w * (size_t)src_h;
    size_t rgba_bytes = pix_count * 4u;
    if (out_rgba_cap == 0) out_rgba = NULL;
    else if (out_rgba && out_rgba_cap < rgba_bytes) return -20;
    if (out_alpha_cap == 0) out_alpha = NULL;
    else if (out_alpha && out_alpha_cap < pix_count) return -21;
    if (rmbg_bad_composite_args(src_w, src_h, e->header.input_w, bg_mode, bg_rgba, bg_w, bg_h, feather_radius, out_rgba)) return -1;

    uint32_t do_decon = ((effect_flags & RMBG_EFFECT_DECONTAMINATE) != 0u && out_rgba != NULL) ? 1u : 0u;
    uint32_t smooth = e->smooth_cut > 0.0f ? 1u : 0u;
    uint32_t need_post = (feather_radius > 0u || do_decon != 0u || smooth != 0u) ? 1u : 0u;
    size_t bg_bytes = (bg_mode == RMBG_BG_IMAGE_RGBA && bg_rgba && bg_w > 0 && bg_h > 0)
        ? ((size_t)bg_w * (size_t)bg_h * 4u)
        : 0u;

    if (!ensure_host_buf(e, &e->src_host, src_bytes) ||
        !ensure_dev_buf(e, &e->src_dev, src_bytes) ||
        !ensure_host_buf(e, &e->bg_host, bg_bytes > 0 ? bg_bytes : 16) ||
        !ensure_dev_buf(e, &e->bg_dev, bg_bytes > 0 ? bg_bytes : 16) ||
        !ensure_dev_buf(e, &e->out_rgba_dev, out_rgba ? rgba_bytes : 16) ||
        !ensure_host_buf(e, &e->out_rgba_host, out_rgba ? rgba_bytes : 16) ||
        !ensure_dev_buf(e, &e->out_alpha_dev, (out_alpha || need_post) ? pix_count : 16) ||
        !temporal_ensure(e, src_w, src_h, src_ch) ||
        !ensure_host_buf(e, &e->out_alpha_host, out_alpha ? pix_count : 16)) {
        return -3;
    }
    if (feather_radius > 0u && !ensure_dev_buf(e, &e->tmp_alpha_dev, pix_count)) return -4;
    if (bg_mode == RMBG_BG_BLUR_SOURCE && out_rgba != NULL) {
        if (!ensure_dev_buf(e, &e->blur_tmp_dev, rgba_bytes) ||
            !ensure_dev_buf(e, &e->blur_dst_dev, rgba_bytes)) {
            return -23;
        }
    }
    DeconLevels decon = decon_levels(src_w, src_h);
    if (do_decon && !ensure_dev_buf(e, &e->decon_dev, decon.bytes)) return -4;

    memcpy(e->src_host.mapped, src_pixels, src_bytes);
    if (bg_bytes > 0) memcpy(e->bg_host.mapped, bg_rgba, bg_bytes);

    double t0 = now_ms();
    if (!begin_cmd(e, true)) return -5;
    copy_buf(e, &e->src_host, &e->src_dev, src_bytes);
    if (bg_bytes > 0) copy_buf(e, &e->bg_host, &e->bg_dev, bg_bytes);
    barrier_xfer_to_compute(e);

    uint32_t eff_bg_mode = bg_mode;
    uint32_t eff_bg_w = bg_w, eff_bg_h = bg_h;
    uint64_t bg_addr = e->bg_dev.addr;
    if (bg_mode == RMBG_BG_BLUR_SOURCE && out_rgba != NULL) {
        uint32_t br = bg_rgb_packed;
        if (br < 1u) br = 1u;
        if (br > 64u) br = 64u;
        PcBlur bp = { e->src_dev.addr, e->blur_tmp_dev.addr, src_w, src_h, src_ch, br };
        dispatch(e, P_BLUR_H, &bp, sizeof(bp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
        barrier_compute(e);
        bp.src = e->blur_tmp_dev.addr;
        bp.tmp = e->blur_dst_dev.addr;
        dispatch(e, P_BLUR_V, &bp, sizeof(bp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
        barrier_compute(e);
        eff_bg_mode = RMBG_BG_IMAGE_RGBA;
        eff_bg_w = src_w;
        eff_bg_h = src_h;
        bg_addr = e->blur_dst_dev.addr;
    }

    PcWarp wp = {
        .cur_src = e->src_dev.addr,
        .key_src = e->key_src_dev.addr,
        .key_alpha = e->key_alpha_dev.addr,
        .bg = bg_addr,
        .out_rgba = e->out_rgba_dev.addr,
        .out_alpha = e->out_alpha_dev.addr,
        .field = e->field_cur.addr,
        .src_w = src_w, .src_h = src_h, .src_ch = src_ch,
        .bg_mode = eff_bg_mode, .bg_rgb = bg_rgb_packed,
        .bg_w = eff_bg_w, .bg_h = eff_bg_h,
        .write_rgba = (out_rgba != NULL && need_post == 0u) ? 1u : 0u,
        .write_alpha = (out_alpha != NULL || need_post != 0u) ? 1u : 0u,
        .bw = div_up(src_w, 16u), .bh = div_up(src_h, 16u),
    };
    dispatch(e, P_WARP, &wp, sizeof(wp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    barrier_compute(e);
    temporal_smooth(e);
    temporal_advance(e, false, true);

    // Before feathering: the unfeathered alpha says which pixels are pure.
    if (do_decon) record_decontaminate(e, &decon, src_w, src_h, src_ch);

    if (feather_radius > 0u) {
        PcFeather fp = { e->out_alpha_dev.addr, e->tmp_alpha_dev.addr, src_w, src_h, feather_radius };
        barrier_compute(e);
        dispatch(e, P_FEATHER_H, &fp, sizeof(fp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
        barrier_compute(e);
        fp.in_a = e->tmp_alpha_dev.addr;
        fp.out_a = e->out_alpha_dev.addr;
        dispatch(e, P_FEATHER_V, &fp, sizeof(fp), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    }

    if (need_post && out_rgba) {
        barrier_compute(e);
        PcApplyComp ac = {
            .alpha = e->out_alpha_dev.addr,
            .src = e->src_dev.addr,
            .bg = bg_addr,
            .out_rgba = e->out_rgba_dev.addr,
            .prob_w = src_w, .prob_h = src_h,
            .dst_w = src_w, .dst_h = src_h, .src_ch = src_ch,
            .bg_mode = eff_bg_mode, .bg_rgb = bg_rgb_packed,
            .bg_w = eff_bg_w, .bg_h = eff_bg_h,
            .write_rgba = 1u, .write_alpha = 0u, .stretch = do_decon,
        };
        if (do_decon) decon_apply_args(e, &decon, &ac);
        dispatch(e, P_APPLY_COMP, &ac, sizeof(ac), div_up(src_w, 16u), div_up(src_h, 16u), 1u);
    }

    if (out_rgba || out_alpha) {
        barrier_compute_to_xfer(e);
        if (out_rgba) copy_buf(e, &e->out_rgba_dev, &e->out_rgba_host, rgba_bytes);
        if (out_alpha) copy_buf(e, &e->out_alpha_dev, &e->out_alpha_host, pix_count);
        barrier_xfer_to_host(e);
    }
    if (!submit_wait(e, true, t0, out_gpu_ms)) {
        temporal_forget(e);
        return -5;
    }
    if (out_rgba) memcpy(out_rgba, e->out_rgba_host.mapped, rgba_bytes);
    if (out_alpha) memcpy(out_alpha, e->out_alpha_host.mapped, pix_count);
    return 0;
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
