// The Vulkan adapter behind engine_backend.h: device, buffers and command stream.
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include "vulkan/vulkan.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "engine_backend.h"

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

enum { MAX_DEVICES = 16, MAX_QFAM = 16, COPIERS = 4, COPY_CHUNK = 8 << 20 };

// Shaders embedded by tools/shaders.sh.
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

typedef struct {
    const char *name;
    const uint32_t *code;
    size_t bytes;
    uint32_t tile[3];  // the part of the output one workgroup covers
} KernelSpec;

#define KSPEC(n, ...) { #n, CODE_##n, sizeof(CODE_##n), { __VA_ARGS__ } }
static const KernelSpec KERNELS[RMBG_K_COUNT] = {
    [RMBG_K_FP16_ADD_ONE] = KSPEC(fp16_add_one, 1, 1, 1),
    [RMBG_K_LANCZOS_H] = KSPEC(preprocess_lanczos_h, 16, 16, 1),
    [RMBG_K_LANCZOS_V] = KSPEC(preprocess_lanczos_v, 16, 16, 1),
    [RMBG_K_CONV_IN] = KSPEC(conv2d_in_3ch, 16, 4, 4),
    [RMBG_K_CONV_OUT1] = KSPEC(conv2d_out_1ch, 16, 16, 1),
    [RMBG_K_CONV_HALO_N64] = KSPEC(conv2d_halo_n64, 64, 8, 8),
    [RMBG_K_CONV_TILED] = KSPEC(conv2d_tiled, 64, 64, 1),
    [RMBG_K_MAXPOOL] = KSPEC(maxpool2d_2x2, 16, 4, 4),
    [RMBG_K_UPSAMPLE_V4] = KSPEC(upsample_vec4, 16, 4, 4),
    [RMBG_K_UPSAMPLE_S] = KSPEC(upsample_scalar, 1, 16, 16),
    [RMBG_K_CONCAT] = KSPEC(concat_channels, 32, 8, 1),
    [RMBG_K_ADD] = KSPEC(add_fp16, 256, 1, 1),
    [RMBG_K_RESET_MM] = KSPEC(reset_minmax, 1, 1, 1),
    [RMBG_K_SIGMOID_MM] = KSPEC(sigmoid_minmax, 256, 1, 1),
    [RMBG_K_COMPOSITE] = KSPEC(stretch_composite, 16, 16, 1),
    [RMBG_K_COMPOSITE_REFINE] = KSPEC(stretch_composite_refine, 16, 16, 1),
    [RMBG_K_BLUR_H] = KSPEC(bg_blur_h, 16, 16, 1),
    [RMBG_K_BLUR_V] = KSPEC(bg_blur_v, 16, 16, 1),
    [RMBG_K_FEATHER_H] = KSPEC(feather_h, 16, 16, 1),
    [RMBG_K_FEATHER_V] = KSPEC(feather_v, 16, 16, 1),
    [RMBG_K_APPLY_COMPOSITE] = KSPEC(apply_composite, 16, 16, 1),
    [RMBG_K_LUMA] = KSPEC(temporal_luma, 16, 16, 1),
    [RMBG_K_MOTION] = KSPEC(temporal_motion, 1, 1, 1),
    [RMBG_K_COMPOSE] = KSPEC(temporal_compose, 8, 8, 1),
    [RMBG_K_STATS] = KSPEC(temporal_stats, 1, 1, 1),
    [RMBG_K_WARP] = KSPEC(temporal_warp, 16, 16, 1),
    [RMBG_K_SMOOTH] = KSPEC(temporal_smooth, 16, 16, 1),
    [RMBG_K_REFINE_DOWN] = KSPEC(refine_down, 16, 16, 1),
    [RMBG_K_REFINE_COLOR] = KSPEC(refine_color, 16, 16, 1),
    [RMBG_K_REFINE_FIT] = KSPEC(refine_fit, 16, 16, 1),
    [RMBG_K_REFINE_MEAN] = KSPEC(refine_mean, 16, 16, 1),
    [RMBG_K_DECON_SEED] = KSPEC(decon_seed, 16, 16, 1),
    [RMBG_K_DECON_REDUCE] = KSPEC(decon_reduce, 16, 16, 1),
    [RMBG_K_DECON_FILL] = KSPEC(decon_fill, 16, 16, 1),
};
static const KernelSpec HALO_N64_DOT = KSPEC(conv2d_halo_n64_dot, 64, 8, 8);
static const KernelSpec TILED_DOT = KSPEC(conv2d_tiled_dot, 64, 64, 1);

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

typedef struct {
    VkBuf dev;
    VkBuf host;  // staging, only for buffers the CPU uploads or reads
} BufPair;

struct RmbgGpu {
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
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 16];

#define DECL_FN(n) PFN_##n n;
    VK_FUNCS(DECL_FN)
#undef DECL_FN

    VkPipelineLayout layout;
    VkPipeline pipelines[RMBG_K_COUNT];
    VkCommandPool pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool qpool;

    BufPair bufs[RMBG_MAX_BUFS];
    VkAccessFlags last_write;  // of the commands recorded so far in this frame
    double begin_ms;
};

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

static void free_buf(RmbgGpu *e, VkBuf *b) {
    if (!b) return;
    if (b->buf) e->vkDestroyBuffer(e->device, b->buf, NULL);
    if (b->mem) e->vkFreeMemory(e->device, b->mem, NULL);
    memset(b, 0, sizeof(*b));
}

static bool alloc_buf(
    RmbgGpu *e,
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

static bool supports_features(RmbgGpu *e, VkPhysicalDevice pd, bool *out_dot) {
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
    RmbgGpu *gpu;
    int idx;
    const KernelSpec *spec;
    VkResult res;
} PipeBuild;

static void *build_pipe_worker(void *arg) {
    PipeBuild *pb = (PipeBuild *)arg;
    RmbgGpu *e = pb->gpu;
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

void rmbg_gpu_close(RmbgGpu *e) {
    if (!e) return;
    if (e->device) {
        e->vkDeviceWaitIdle(e->device);
        for (int i = 0; i < RMBG_MAX_BUFS; i++) {
            free_buf(e, &e->bufs[i].dev);
            free_buf(e, &e->bufs[i].host);
        }
        for (int i = 0; i < RMBG_K_COUNT; i++) {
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
    free(e);
}

static bool init_vk(RmbgGpu *e, char *err, size_t err_cap) {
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
    snprintf(e->name, sizeof(e->name), "%s (Vulkan)", best_props.deviceName);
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
        .size = RMBG_MAX_ARG_BYTES,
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

    PipeBuild builds[RMBG_K_COUNT];
    pthread_t threads[RMBG_K_COUNT];
    bool spawned[RMBG_K_COUNT];
    for (int i = 0; i < RMBG_K_COUNT; i++) {
        const KernelSpec *spec = &KERNELS[i];
        if (e->has_mixed_dot && i == RMBG_K_CONV_HALO_N64) spec = &HALO_N64_DOT;
        if (e->has_mixed_dot && i == RMBG_K_CONV_TILED) spec = &TILED_DOT;
        builds[i] = (PipeBuild){ .gpu = e, .idx = i, .spec = spec, .res = VK_ERROR_UNKNOWN };
        spawned[i] = pthread_create(&threads[i], NULL, build_pipe_worker, &builds[i]) == 0;
        if (!spawned[i]) build_pipe_worker(&builds[i]);
    }
    const char *failed_name = NULL;
    VkResult failed_res = VK_SUCCESS;
    for (int i = 0; i < RMBG_K_COUNT; i++) {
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

RmbgGpu *rmbg_gpu_open(char *err, size_t err_cap) {
    RmbgGpu *e = (RmbgGpu *)calloc(1, sizeof(*e));
    if (!e) {
        set_err(err, err_cap, "out of memory");
        return NULL;
    }
    if (!init_vk(e, err, err_cap)) {
        rmbg_gpu_close(e);
        return NULL;
    }
    return e;
}

const char *rmbg_gpu_name(const RmbgGpu *e) {
    return e->name;
}

static bool grow(RmbgGpu *e, VkBuf *b, uint64_t need, bool host) {
    if (b->buf && b->size >= need) return true;
    free_buf(e, b);
    if (!host) return alloc_buf(e, b, need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false);
    VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    return alloc_buf(e, b, need, req, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
}

bool rmbg_gpu_reserve(RmbgGpu *e, uint32_t buf, uint64_t bytes, bool cpu) {
    if (bytes == 0) bytes = 16;
    return grow(e, &e->bufs[buf].dev, bytes, false) && (!cpu || grow(e, &e->bufs[buf].host, bytes, true));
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

bool rmbg_gpu_begin(RmbgGpu *e) {
    if (e->vkWaitForFences(e->device, 1, &e->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (e->vkBeginCommandBuffer(e->cmd, &bi) != VK_SUCCESS) return false;
    e->last_write = 0;
    e->begin_ms = now_ms();
    if (e->qpool) {
        e->vkCmdResetQueryPool(e->cmd, e->qpool, 0, 2);
        e->vkCmdWriteTimestamp(e->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, e->qpool, 0);
    }
    return true;
}

static VkPipelineStageFlags stage_of(VkAccessFlags access) {
    if (access & VK_ACCESS_HOST_READ_BIT) return VK_PIPELINE_STAGE_HOST_BIT;
    if (access & (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)) return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_TRANSFER_BIT;
}

// Makes earlier writes visible to `reads`. A copy after a copy needs none: see engine_backend.h.
static void barrier(RmbgGpu *e, VkAccessFlags reads, VkAccessFlags writes) {
    VkAccessFlags before = e->last_write;
    e->last_write = writes;
    if (!before || (before == VK_ACCESS_TRANSFER_WRITE_BIT && writes == before)) return;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = before,
        .dstAccessMask = reads | writes,
    };
    e->vkCmdPipelineBarrier(e->cmd, stage_of(before), stage_of(reads), 0, 1, &mb, 0, NULL, 0, NULL);
}

static void copy_buf(RmbgGpu *e, const VkBuf *from, const VkBuf *to, uint64_t bytes) {
    VkBufferCopy reg = { .size = bytes };
    barrier(e, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    e->vkCmdCopyBuffer(e->cmd, from->buf, to->buf, 1, &reg);
}

void rmbg_gpu_upload(RmbgGpu *e, uint32_t buf, const void *data, uint64_t bytes) {
    memcpy(e->bufs[buf].host.mapped, data, bytes);
    copy_buf(e, &e->bufs[buf].host, &e->bufs[buf].dev, bytes);
}

void rmbg_gpu_copy(RmbgGpu *e, uint32_t from, uint32_t to, uint64_t bytes) {
    copy_buf(e, &e->bufs[from].dev, &e->bufs[to].dev, bytes);
}

void rmbg_gpu_run(RmbgGpu *e, RmbgKernel kernel, const RmbgBind *binds, int bind_count,
                  const void *params, uint32_t param_bytes, uint32_t x, uint32_t y, uint32_t z) {
    uint8_t push[RMBG_MAX_ARG_BYTES];
    for (int i = 0; i < bind_count; i++) {
        uint64_t addr = e->bufs[binds[i].buf].dev.addr + binds[i].offset;
        memcpy(push + (size_t)i * 8u, &addr, 8);
    }
    uint32_t bytes = (uint32_t)bind_count * 8u;
    if (param_bytes > 0) memcpy(push + bytes, params, param_bytes);
    bytes += param_bytes;
    const uint32_t *tile = KERNELS[kernel].tile;
    barrier(e, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    e->vkCmdBindPipeline(e->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, e->pipelines[kernel]);
    e->vkCmdPushConstants(e->cmd, e->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, push);
    e->vkCmdDispatch(e->cmd, div_up(x, tile[0]), div_up(y, tile[1]), div_up(z, tile[2]));
}

static float elapsed_ms(RmbgGpu *e) {
    uint64_t ts[2] = {0, 0};
    if (e->qpool &&
        e->vkGetQueryPoolResults(e->device, e->qpool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
        ts[1] >= ts[0]) {
        return (float)((double)(ts[1] - ts[0]) * (double)e->timestamp_period_ns * 1e-6);
    }
    return (float)(now_ms() - e->begin_ms);
}

static bool submit_wait(RmbgGpu *e) {
    if (e->qpool) e->vkCmdWriteTimestamp(e->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->qpool, 1);
    if (e->vkEndCommandBuffer(e->cmd) != VK_SUCCESS) return false;
    if (e->vkResetFences(e->device, 1, &e->fence) != VK_SUCCESS) return false;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &e->cmd,
    };
    return e->vkQueueSubmit(e->queue, 1, &si, e->fence) == VK_SUCCESS &&
           e->vkWaitForFences(e->device, 1, &e->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

bool rmbg_gpu_finish(RmbgGpu *e, const RmbgRead *reads, int read_count, float *out_gpu_ms, char *err, size_t err_cap) {
    for (int i = 0; i < read_count; i++) {
        const BufPair *b = &e->bufs[reads[i].buf];
        copy_buf(e, &b->dev, &b->host, reads[i].bytes);
    }
    if (read_count > 0) barrier(e, VK_ACCESS_HOST_READ_BIT, 0);
    if (!submit_wait(e)) {
        set_err(err, err_cap, "Vulkan execution failed");
        return false;
    }
    if (out_gpu_ms) *out_gpu_ms = elapsed_ms(e);
    for (int i = 0; i < read_count; i++) memcpy(reads[i].to, e->bufs[reads[i].buf].host.mapped, reads[i].bytes);
    return true;
}

bool rmbg_gpu_load_weights(RmbgGpu *e, const void *map, size_t len, bool *keeps_map, char *err, size_t err_cap) {
    const uint8_t *src = (const uint8_t *)map;
    VkBuf *weights = &e->bufs[RMBG_BUF_WEIGHTS].dev;
    *keeps_map = false;
    VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (alloc_buf(e, weights, len, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hv, 0, true)) {
        CopyPart parts[COPIERS];
        pthread_t threads[COPIERS];
        bool ok[COPIERS];
        size_t each = align_up_u64((len + COPIERS - 1u) / COPIERS, 16384u);
        for (int i = 0; i < COPIERS; i++) {
            size_t at = (size_t)i * each;
            if (at > len) at = len;
            size_t n = (len - at < each) ? (len - at) : each;
            parts[i] = (CopyPart){ (uint8_t *)weights->mapped + at, src + at, n };
            ok[i] = (n > 0) && (pthread_create(&threads[i], NULL, copy_part_fn, &parts[i]) == 0);
            if (n > 0 && !ok[i]) copy_part_fn(&parts[i]);
        }
        for (int i = 0; i < COPIERS; i++) {
            if (ok[i]) pthread_join(threads[i], NULL);
        }
        return true;
    }

    if (!alloc_buf(e, weights, len, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false)) {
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
        if (!rmbg_gpu_begin(e)) {
            free_buf(e, &stage);
            set_err(err, err_cap, "staging begin failed");
            return false;
        }
        VkBufferCopy reg = { .srcOffset = 0, .dstOffset = at, .size = n };
        e->vkCmdCopyBuffer(e->cmd, stage.buf, weights->buf, 1, &reg);
        if (!submit_wait(e)) {
            free_buf(e, &stage);
            set_err(err, err_cap, "staging copy failed");
            return false;
        }
    }
    free_buf(e, &stage);
    return true;
}
