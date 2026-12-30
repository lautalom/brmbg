#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
#include "metal_engine.h"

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
#define FLAG_ALIGN_CORNERS (1u << 1)
#define FLAG_HALF_PIXEL (1u << 2)
#define FLAG_OUTPUT_FP32 (1u << 3)
#define FLAG_CONV_IN_4CH (1u << 4)
#define FLAG_CONV_OUT_1CH (1u << 5)

#define THUMB_W 128u
#define THUMB_H 72u
#define BLOCK_COLS (THUMB_W / 8u)
#define BLOCK_ROWS (THUMB_H / 8u)
#define NUM_BLOCKS (BLOCK_COLS * BLOCK_ROWS)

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

// Params structs mirrored in MSL
typedef struct {
    uint32_t src_w, src_h, src_ch;
    uint32_t dst_w, dst_h;
    float mean[3];
    float std[3];
    float max_px_inv;
} PreprocessParams;

typedef struct {
    uint32_t h_in, w_in, c_in;
    uint32_t h_out, w_out, c_out;
    uint32_t kh, kw, sh, sw, ph, pw, dh, dw;
    uint32_t n_pad, fuse_relu;
} ConvParams;

typedef struct {
    uint32_t h_in, w_in, c_in;
    uint32_t h_out, w_out;
    uint32_t c_in1;
    uint32_t mode_flags;
} ElemParams;

typedef struct {
    uint32_t prob_w, prob_h;
    uint32_t dst_w, dst_h;
    uint32_t src_ch;
    uint32_t bg_mode;
    uint32_t bg_rgb;
    uint32_t bg_w, bg_h;
    uint32_t write_rgba;
    uint32_t write_alpha;
    uint32_t stretch;
} CompositeParams;

typedef struct {
    uint32_t w, h, radius;
} FeatherParams;

typedef struct {
    uint32_t src_w, src_h, src_ch;
} ThumbParams;

typedef struct {
    uint32_t src_w, src_h, src_ch;
    uint32_t bg_mode, bg_rgb, bg_w, bg_h;
    uint32_t write_rgba, write_alpha;
} RefineParams;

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
    return (x + a - 1) & ~(a - 1);
}

static const char *kMetalSource =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct PreprocessParams {\n"
"    uint src_w, src_h, src_ch;\n"
"    uint dst_w, dst_h;\n"
"    float mean0, mean1, mean2;\n"
"    float std0, std1, std2;\n"
"    float max_px_inv;\n"
"};\n"
"\n"
"struct ConvParams {\n"
"    uint h_in, w_in, c_in;\n"
"    uint h_out, w_out, c_out;\n"
"    uint kh, kw, sh, sw, ph, pw, dh, dw;\n"
"    uint n_pad, fuse_relu;\n"
"};\n"
"\n"
"struct ElemParams {\n"
"    uint h_in, w_in, c_in;\n"
"    uint h_out, w_out;\n"
"    uint c_in1;\n"
"    uint mode_flags;\n"
"};\n"
"\n"
"struct CompositeParams {\n"
"    uint prob_w, prob_h;\n"
"    uint dst_w, dst_h;\n"
"    uint src_ch;\n"
"    uint bg_mode;\n"
"    uint bg_rgb;\n"
"    uint bg_w, bg_h;\n"
"    uint write_rgba;\n"
"    uint write_alpha;\n"
"    uint stretch;\n"
"};\n"
"\n"
"struct FeatherParams {\n"
"    uint w, h, radius;\n"
"};\n"
"\n"
"struct ThumbParams {\n"
"    uint src_w, src_h, src_ch;\n"
"};\n"
"\n"
"struct RefineParams {\n"
"    uint src_w, src_h, src_ch;\n"
"    uint bg_mode, bg_rgb, bg_w, bg_h;\n"
"    uint write_rgba, write_alpha;\n"
"};\n"
"\n"
"inline float sample_src_ch(device const uchar *src, uint w, uint h, uint ch, float sx, float sy, uint c) {\n"
"    sx = clamp(sx, 0.0f, float(w - 1));\n"
"    sy = clamp(sy, 0.0f, float(h - 1));\n"
"    uint x0 = uint(floor(sx));\n"
"    uint y0 = uint(floor(sy));\n"
"    uint x1 = min(x0 + 1u, w - 1u);\n"
"    uint y1 = min(y0 + 1u, h - 1u);\n"
"    float fx = sx - float(x0);\n"
"    float fy = sy - float(y0);\n"
"    float v00 = float(src[(y0 * w + x0) * ch + c]);\n"
"    float v01 = float(src[(y0 * w + x1) * ch + c]);\n"
"    float v10 = float(src[(y1 * w + x0) * ch + c]);\n"
"    float v11 = float(src[(y1 * w + x1) * ch + c]);\n"
"    float top = v00 + (v01 - v00) * fx;\n"
"    float bot = v10 + (v11 - v10) * fx;\n"
"    return top + (bot - top) * fy;\n"
"}\n"
"\n"
"kernel void fp16_add_one(\n"
"    device const half *a [[buffer(0)]],\n"
"    device const half *b [[buffer(1)]],\n"
"    device half *c [[buffer(2)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    c[gid] = a[gid] + b[gid];\n"
"}\n"
"\n"
"kernel void preprocess_rgb_to_nhwc_fp16(\n"
"    device const uchar *src [[buffer(0)]],\n"
"    device half4 *dst [[buffer(1)]],\n"
"    constant PreprocessParams &p [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;\n"
"    float scale_x = float(p.src_w) / float(p.dst_w);\n"
"    float scale_y = float(p.src_h) / float(p.dst_h);\n"
"    float r = 0.0f, g = 0.0f, b = 0.0f;\n"
"    if (scale_x > 1.25f || scale_y > 1.25f) {\n"
"        float x0f = float(gid.x) * scale_x;\n"
"        float x1f = float(gid.x + 1u) * scale_x;\n"
"        float y0f = float(gid.y) * scale_y;\n"
"        float y1f = float(gid.y + 1u) * scale_y;\n"
"        uint x0 = min(uint(floor(x0f)), p.src_w - 1u);\n"
"        uint x1 = min(max(x0 + 1u, uint(ceil(x1f))), p.src_w);\n"
"        uint y0 = min(uint(floor(y0f)), p.src_h - 1u);\n"
"        uint y1 = min(max(y0 + 1u, uint(ceil(y1f))), p.src_h);\n"
"        float wsum = 0.0f;\n"
"        for (uint y = y0; y < y1; y++) {\n"
"            float wy = min(float(y + 1u), y1f) - max(float(y), y0f);\n"
"            if (wy <= 0.0f) continue;\n"
"            for (uint x = x0; x < x1; x++) {\n"
"                float wx = min(float(x + 1u), x1f) - max(float(x), x0f);\n"
"                if (wx <= 0.0f) continue;\n"
"                float w = wx * wy;\n"
"                uint off = (y * p.src_w + x) * p.src_ch;\n"
"                r += w * float(src[off]);\n"
"                g += w * float(src[off + 1u]);\n"
"                b += w * float(src[off + 2u]);\n"
"                wsum += w;\n"
"            }\n"
"        }\n"
"        if (wsum > 0.0f) { float inv = 1.0f / wsum; r *= inv; g *= inv; b *= inv; }\n"
"    } else {\n"
"        float sx = (float(gid.x) + 0.5f) * scale_x - 0.5f;\n"
"        float sy = (float(gid.y) + 0.5f) * scale_y - 0.5f;\n"
"        r = sample_src_ch(src, p.src_w, p.src_h, p.src_ch, sx, sy, 0);\n"
"        g = sample_src_ch(src, p.src_w, p.src_h, p.src_ch, sx, sy, 1);\n"
"        b = sample_src_ch(src, p.src_w, p.src_h, p.src_ch, sx, sy, 2);\n"
"    }\n"
"    r = (r * p.max_px_inv - p.mean0) / p.std0;\n"
"    g = (g * p.max_px_inv - p.mean1) / p.std1;\n"
"    b = (b * p.max_px_inv - p.mean2) / p.std2;\n"
"    dst[gid.y * p.dst_w + gid.x] = half4(half(r), half(g), half(b), 0.0h);\n"
"}\n"
"\n"
"// conv_in: x is [H_in, W_in, 4] FP16, w is [C_out, 3, 3, 4] FP16, b is [C_out] FP32\n"
"kernel void conv2d_in_3ch_fp16(\n"
"    device const half4 *x [[buffer(0)]],\n"
"    device const half4 *w [[buffer(1)]],\n"
"    device const float *b [[buffer(2)]],\n"
"    device half4 *out [[buffer(3)]],\n"
"    constant ConvParams &p [[buffer(4)]],\n"
"    uint3 gid [[thread_position_in_grid]]) {\n"
"    uint co4 = gid.x;\n"
"    uint ow = gid.y;\n"
"    uint oh = gid.z;\n"
"    uint c4 = p.c_out >> 2;\n"
"    if (co4 >= c4 || ow >= p.w_out || oh >= p.h_out) return;\n"
"    uint co = co4 * 4;\n"
"    float4 acc = float4(b[co], b[co+1], b[co+2], b[co+3]);\n"
"    int ih_base = int(oh * p.sh) - int(p.ph);\n"
"    int iw_base = int(ow * p.sw) - int(p.pw);\n"
"    for (uint ky = 0; ky < 3; ky++) {\n"
"        int ih = ih_base + int(ky);\n"
"        if (ih < 0 || ih >= int(p.h_in)) continue;\n"
"        for (uint kx = 0; kx < 3; kx++) {\n"
"            int iw = iw_base + int(kx);\n"
"            if (iw < 0 || iw >= int(p.w_in)) continue;\n"
"            float4 xv = float4(x[uint(ih) * p.w_in + uint(iw)]);\n"
"            uint tap = ky * 3 + kx;\n"
"            acc.x += dot(xv, float4(w[(co + 0) * 9 + tap]));\n"
"            acc.y += dot(xv, float4(w[(co + 1) * 9 + tap]));\n"
"            acc.z += dot(xv, float4(w[(co + 2) * 9 + tap]));\n"
"            acc.w += dot(xv, float4(w[(co + 3) * 9 + tap]));\n"
"        }\n"
"    }\n"
"    if (p.fuse_relu) acc = max(acc, 0.0f);\n"
"    out[(oh * p.w_out + ow) * c4 + co4] = half4(acc);\n"
"}\n"
"\n"
"// side1: c_out = 1, x is [H_in, W_in, C_in] FP16, w is [1, 3, 3, C_in] FP16, b is [1] FP32\n"
"kernel void conv2d_out_1ch_fp16(\n"
"    device const half4 *x [[buffer(0)]],\n"
"    device const half4 *w [[buffer(1)]],\n"
"    device const float *b [[buffer(2)]],\n"
"    device half *out [[buffer(3)]],\n"
"    constant ConvParams &p [[buffer(4)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint ow = gid.x;\n"
"    uint oh = gid.y;\n"
"    if (ow >= p.w_out || oh >= p.h_out) return;\n"
"    uint c4 = p.c_in >> 2;\n"
"    float acc = b[0];\n"
"    int ih_base = int(oh * p.sh) - int(p.ph);\n"
"    int iw_base = int(ow * p.sw) - int(p.pw);\n"
"    for (uint ky = 0; ky < p.kh; ky++) {\n"
"        int ih = ih_base + int(ky * p.dh);\n"
"        if (ih < 0 || ih >= int(p.h_in)) continue;\n"
"        for (uint kx = 0; kx < p.kw; kx++) {\n"
"            int iw = iw_base + int(kx * p.dw);\n"
"            if (iw < 0 || iw >= int(p.w_in)) continue;\n"
"            device const half4 *xp = x + (uint(ih) * p.w_in + uint(iw)) * c4;\n"
"            device const half4 *wp = w + (ky * p.kw + kx) * c4;\n"
"            for (uint ci = 0; ci < c4; ci++) {\n"
"                acc += dot(float4(xp[ci]), float4(wp[ci]));\n"
"            }\n"
"        }\n"
"    }\n"
"    if (p.fuse_relu) acc = max(acc, 0.0f);\n"
"    out[oh * p.w_out + ow] = half(acc);\n"
"}\n"
"\n"
"// High-throughput implicit-GEMM Conv2D using simdgroup_matrix FP16->FP32 accumulation.\n"
"// BM=32, BN=32, BK=16, 4 simdgroups (128 threads/TG).\n"
"kernel void conv2d_simdgroup_fp16(\n"
"    device const half *x [[buffer(0)]],\n"
"    device const half *w [[buffer(1)]],\n"
"    device const float *b [[buffer(2)]],\n"
"    device half *out [[buffer(3)]],\n"
"    constant ConvParams &p [[buffer(4)]],\n"
"    uint2 tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
"    constexpr uint AS_STRIDE = 24;\n"
"    constexpr uint BS_STRIDE = 32;\n"
"    threadgroup half As[32 * AS_STRIDE];\n"
"    threadgroup half Bs[16 * BS_STRIDE];\n"
"    threadgroup float Cs[32 * 32];\n"
"\n"
"    uint tg_n = tgid.x * 32u;\n"
"    uint tg_m = tgid.y * 32u;\n"
"    uint M = p.h_out * p.w_out;\n"
"\n"
"    uint sg_r = (sg_id >> 1) * 16u;\n"
"    uint sg_c = (sg_id & 1u) * 16u;\n"
"\n"
"    simdgroup_matrix<float, 8, 8> C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_matrix<float, 8, 8> C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_matrix<float, 8, 8> C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"    simdgroup_matrix<float, 8, 8> C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
"\n"
"    // Precompute spatial coordinates for A-tile loader (128 threads -> 32x16 halves via half4).\n"
"    uint a_row = tid >> 2;\n"
"    uint a_col4 = (tid & 3u) * 4u;\n"
"    uint m_a = tg_m + a_row;\n"
"    bool m_a_ok = (m_a < M);\n"
"    int oh_a = m_a_ok ? int(m_a / p.w_out) : 0;\n"
"    int ow_a = m_a_ok ? int(m_a % p.w_out) : 0;\n"
"    int ih_base = oh_a * int(p.sh) - int(p.ph);\n"
"    int iw_base = ow_a * int(p.sw) - int(p.pw);\n"
"\n"
"    // Precompute coordinates for B-tile loader (128 threads -> 16x32 halves via half4).\n"
"    uint b_row = tid >> 3;\n"
"    uint b_col4 = (tid & 7u) * 4u;\n"
"    uint n_b = tg_n + b_col4;\n"
"    bool n_b_ok4 = (n_b + 3u < p.c_out);\n"
"\n"
"    for (uint ky = 0; ky < p.kh; ky++) {\n"
"        int ih = ih_base + int(ky * p.dh);\n"
"        bool ih_ok = m_a_ok && (ih >= 0) && (ih < int(p.h_in));\n"
"        for (uint kx = 0; kx < p.kw; kx++) {\n"
"            int iw = iw_base + int(kx * p.dw);\n"
"            bool in_ok = ih_ok && (iw >= 0) && (iw < int(p.w_in));\n"
"            uint tap_k = (ky * p.kw + kx) * p.c_in;\n"
"            uint x_pix = in_ok ? (uint(ih) * p.w_in + uint(iw)) * p.c_in : 0u;\n"
"\n"
"            for (uint ci = 0; ci < p.c_in; ci += 16u) {\n"
"                half4 av = half4(0.0h);\n"
"                if (in_ok && (ci + a_col4 + 3u < p.c_in)) {\n"
"                    av = *reinterpret_cast<device const half4 *>(x + x_pix + ci + a_col4);\n"
"                }\n"
"                *reinterpret_cast<threadgroup half4 *>(&As[a_row * AS_STRIDE + a_col4]) = av;\n"
"\n"
"                half4 bv = half4(0.0h);\n"
"                if (ci + b_row < p.c_in) {\n"
"                    uint w_off = (tap_k + ci + b_row) * p.n_pad + n_b;\n"
"                    if (n_b_ok4) {\n"
"                        bv = *reinterpret_cast<device const half4 *>(w + w_off);\n"
"                    } else if (n_b < p.c_out) {\n"
"                        bv.x = w[w_off];\n"
"                        bv.y = (n_b + 1u < p.c_out) ? w[w_off + 1u] : 0.0h;\n"
"                        bv.z = (n_b + 2u < p.c_out) ? w[w_off + 2u] : 0.0h;\n"
"                    }\n"
"                }\n"
"                *reinterpret_cast<threadgroup half4 *>(&Bs[b_row * BS_STRIDE + b_col4]) = bv;\n"
"\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"                simdgroup_matrix<half, 8, 8> A0, A1, B0, B1;\n"
"                simdgroup_load(A0, &As[sg_r * AS_STRIDE + 0], AS_STRIDE);\n"
"                simdgroup_load(A1, &As[(sg_r + 8u) * AS_STRIDE + 0], AS_STRIDE);\n"
"                simdgroup_load(B0, &Bs[0 * BS_STRIDE + sg_c], BS_STRIDE);\n"
"                simdgroup_load(B1, &Bs[0 * BS_STRIDE + sg_c + 8u], BS_STRIDE);\n"
"                simdgroup_multiply_accumulate(C00, A0, B0, C00);\n"
"                simdgroup_multiply_accumulate(C01, A0, B1, C01);\n"
"                simdgroup_multiply_accumulate(C10, A1, B0, C10);\n"
"                simdgroup_multiply_accumulate(C11, A1, B1, C11);\n"
"\n"
"                simdgroup_load(A0, &As[sg_r * AS_STRIDE + 8], AS_STRIDE);\n"
"                simdgroup_load(A1, &As[(sg_r + 8u) * AS_STRIDE + 8], AS_STRIDE);\n"
"                simdgroup_load(B0, &Bs[8 * BS_STRIDE + sg_c], BS_STRIDE);\n"
"                simdgroup_load(B1, &Bs[8 * BS_STRIDE + sg_c + 8u], BS_STRIDE);\n"
"                simdgroup_multiply_accumulate(C00, A0, B0, C00);\n"
"                simdgroup_multiply_accumulate(C01, A0, B1, C01);\n"
"                simdgroup_multiply_accumulate(C10, A1, B0, C10);\n"
"                simdgroup_multiply_accumulate(C11, A1, B1, C11);\n"
"\n"
"                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    simdgroup_store(C00, &Cs[sg_r * 32u + sg_c], 32);\n"
"    simdgroup_store(C01, &Cs[sg_r * 32u + sg_c + 8u], 32);\n"
"    simdgroup_store(C10, &Cs[(sg_r + 8u) * 32u + sg_c], 32);\n"
"    simdgroup_store(C11, &Cs[(sg_r + 8u) * 32u + sg_c + 8u], 32);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    uint r0 = tid >> 3;\n"
"    uint c4 = (tid & 7u) * 4u;\n"
"    uint n_out = tg_n + c4;\n"
"    if (n_out < p.c_out) {\n"
"        bool ok4 = (n_out + 3u < p.c_out);\n"
"        float4 bias = ok4\n"
"            ? float4(b[n_out], b[n_out+1], b[n_out+2], b[n_out+3])\n"
"            : float4(b[n_out],\n"
"                     n_out+1u < p.c_out ? b[n_out+1u] : 0.0f,\n"
"                     n_out+2u < p.c_out ? b[n_out+2u] : 0.0f, 0.0f);\n"
"        for (uint rr = 0; rr < 2; rr++) {\n"
"            uint row = r0 + rr * 16u;\n"
"            uint m_out = tg_m + row;\n"
"            if (m_out < M) {\n"
"                float4 v = *reinterpret_cast<threadgroup float4 *>(&Cs[row * 32u + c4]) + bias;\n"
"                if (p.fuse_relu) v = max(v, 0.0f);\n"
"                uint out_off = m_out * p.c_out + n_out;\n"
"                if (ok4) {\n"
"                    *reinterpret_cast<device half4 *>(out + out_off) = half4(v);\n"
"                } else {\n"
"                    out[out_off] = half(v.x);\n"
"                    if (n_out + 1u < p.c_out) out[out_off + 1u] = half(v.y);\n"
"                    if (n_out + 2u < p.c_out) out[out_off + 2u] = half(v.z);\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void maxpool2d_2x2_fp16(\n"
"    device const half4 *x [[buffer(0)]],\n"
"    device half4 *out [[buffer(1)]],\n"
"    constant ElemParams &p [[buffer(2)]],\n"
"    uint3 gid [[thread_position_in_grid]]) {\n"
"    uint c4 = p.c_in >> 2;\n"
"    if (gid.x >= c4 || gid.y >= p.w_out || gid.z >= p.h_out) return;\n"
"    uint iy = gid.z * 2u;\n"
"    uint ix = gid.y * 2u;\n"
"    half4 v00 = x[(iy * p.w_in + ix) * c4 + gid.x];\n"
"    half4 v01 = x[(iy * p.w_in + ix + 1u) * c4 + gid.x];\n"
"    half4 v10 = x[((iy + 1u) * p.w_in + ix) * c4 + gid.x];\n"
"    half4 v11 = x[((iy + 1u) * p.w_in + ix + 1u) * c4 + gid.x];\n"
"    out[(gid.z * p.w_out + gid.y) * c4 + gid.x] = max(max(v00, v01), max(v10, v11));\n"
"}\n"
"\n"
"kernel void upsample_bilinear_fp16_vec4(\n"
"    device const half4 *x [[buffer(0)]],\n"
"    device half4 *out [[buffer(1)]],\n"
"    constant ElemParams &p [[buffer(2)]],\n"
"    uint3 gid [[thread_position_in_grid]]) {\n"
"    uint c4 = p.c_in >> 2;\n"
"    if (gid.x >= c4 || gid.y >= p.w_out || gid.z >= p.h_out) return;\n"
"    float sy = (float(gid.z) + 0.5f) * (float(p.h_in) / float(p.h_out)) - 0.5f;\n"
"    float sx = (float(gid.y) + 0.5f) * (float(p.w_in) / float(p.w_out)) - 0.5f;\n"
"    sy = clamp(sy, 0.0f, float(p.h_in - 1u));\n"
"    sx = clamp(sx, 0.0f, float(p.w_in - 1u));\n"
"    uint y0 = uint(floor(sy));\n"
"    uint x0 = uint(floor(sx));\n"
"    uint y1 = min(y0 + 1u, p.h_in - 1u);\n"
"    uint x1 = min(x0 + 1u, p.w_in - 1u);\n"
"    float wy = sy - float(y0);\n"
"    float wx = sx - float(x0);\n"
"    float4 v00 = float4(x[(y0 * p.w_in + x0) * c4 + gid.x]);\n"
"    float4 v01 = float4(x[(y0 * p.w_in + x1) * c4 + gid.x]);\n"
"    float4 v10 = float4(x[(y1 * p.w_in + x0) * c4 + gid.x]);\n"
"    float4 v11 = float4(x[(y1 * p.w_in + x1) * c4 + gid.x]);\n"
"    float4 top = v00 + (v01 - v00) * wx;\n"
"    float4 bot = v10 + (v11 - v10) * wx;\n"
"    out[(gid.z * p.w_out + gid.y) * c4 + gid.x] = half4(top + (bot - top) * wy);\n"
"}\n"
"\n"
"kernel void upsample_bilinear_fp16_scalar(\n"
"    device const half *x [[buffer(0)]],\n"
"    device half *out [[buffer(1)]],\n"
"    constant ElemParams &p [[buffer(2)]],\n"
"    uint3 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.c_in || gid.y >= p.w_out || gid.z >= p.h_out) return;\n"
"    float sy = (float(gid.z) + 0.5f) * (float(p.h_in) / float(p.h_out)) - 0.5f;\n"
"    float sx = (float(gid.y) + 0.5f) * (float(p.w_in) / float(p.w_out)) - 0.5f;\n"
"    sy = clamp(sy, 0.0f, float(p.h_in - 1u));\n"
"    sx = clamp(sx, 0.0f, float(p.w_in - 1u));\n"
"    uint y0 = uint(floor(sy));\n"
"    uint x0 = uint(floor(sx));\n"
"    uint y1 = min(y0 + 1u, p.h_in - 1u);\n"
"    uint x1 = min(x0 + 1u, p.w_in - 1u);\n"
"    float wy = sy - float(y0);\n"
"    float wx = sx - float(x0);\n"
"    float v00 = float(x[(y0 * p.w_in + x0) * p.c_in + gid.x]);\n"
"    float v01 = float(x[(y0 * p.w_in + x1) * p.c_in + gid.x]);\n"
"    float v10 = float(x[(y1 * p.w_in + x0) * p.c_in + gid.x]);\n"
"    float v11 = float(x[(y1 * p.w_in + x1) * p.c_in + gid.x]);\n"
"    float top = v00 + (v01 - v00) * wx;\n"
"    float bot = v10 + (v11 - v10) * wx;\n"
"    out[(gid.z * p.w_out + gid.y) * p.c_in + gid.x] = half(top + (bot - top) * wy);\n"
"}\n"
"\n"
"kernel void concat_channels_fp16(\n"
"    device const half4 *a [[buffer(0)]],\n"
"    device const half4 *b [[buffer(1)]],\n"
"    device half4 *out [[buffer(2)]],\n"
"    constant ElemParams &p [[buffer(3)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    uint c0 = p.c_in >> 2;\n"
"    uint c1 = p.c_in1 >> 2;\n"
"    uint co = c0 + c1;\n"
"    uint pix = gid.y;\n"
"    if (gid.x >= co || pix >= p.h_out * p.w_out) return;\n"
"    if (gid.x < c0) {\n"
"        out[pix * co + gid.x] = a[pix * c0 + gid.x];\n"
"    } else {\n"
"        out[pix * co + gid.x] = b[pix * c1 + (gid.x - c0)];\n"
"    }\n"
"}\n"
"\n"
"kernel void add_fp16(\n"
"    device const half4 *a [[buffer(0)]],\n"
"    device const half4 *b [[buffer(1)]],\n"
"    device half4 *out [[buffer(2)]],\n"
"    constant ElemParams &p [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]]) {\n"
"    uint total = (p.h_out * p.w_out * p.c_in) >> 2;\n"
"    if (gid >= total) return;\n"
"    out[gid] = half4(float4(a[gid]) + float4(b[gid]));\n"
"}\n"
"\n"
"inline uint float_to_ordered(float v) {\n"
"    if (!isfinite(v)) v = 0.0f;\n"
"    uint u = as_type<uint>(v);\n"
"    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);\n"
"}\n"
"\n"
"inline float ordered_to_float(uint o) {\n"
"    uint u = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;\n"
"    return as_type<float>(u);\n"
"}\n"
"\n"
"kernel void reset_minmax(device atomic_uint *mm [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
"    if (gid == 0) {\n"
"        atomic_store_explicit(&mm[0], 0xFFFFFFFFu, memory_order_relaxed);\n"
"        atomic_store_explicit(&mm[1], 0u, memory_order_relaxed);\n"
"    }\n"
"}\n"
"\n"
"kernel void sigmoid_and_minmax(\n"
"    device const half *x [[buffer(0)]],\n"
"    device float *out [[buffer(1)]],\n"
"    device atomic_uint *mm [[buffer(2)]],\n"
"    constant uint &count [[buffer(3)]],\n"
"    uint gid [[thread_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint tg_size [[threads_per_threadgroup]]) {\n"
"    threadgroup uint smin[256];\n"
"    threadgroup uint smax[256];\n"
"    uint lo = 0xFFFFFFFFu;\n"
"    uint hi = 0u;\n"
"    if (gid < count) {\n"
"        float v = float(x[gid]);\n"
"        v = isfinite(v) ? clamp(v, -80.0f, 80.0f) : 0.0f;\n"
"        float s = 1.0f / (1.0f + exp(-v));\n"
"        out[gid] = s;\n"
"        uint o = float_to_ordered(s);\n"
"        lo = o; hi = o;\n"
"    }\n"
"    smin[tid] = lo;\n"
"    smax[tid] = hi;\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n"
"        if (tid < s) {\n"
"            smin[tid] = min(smin[tid], smin[tid + s]);\n"
"            smax[tid] = max(smax[tid], smax[tid + s]);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    if (tid == 0) {\n"
"        atomic_fetch_min_explicit(&mm[0], smin[0], memory_order_relaxed);\n"
"        atomic_fetch_max_explicit(&mm[1], smax[0], memory_order_relaxed);\n"
"    }\n"
"}\n"
"\n"
"inline float stretch_prob(float p, float mi, float ma, uint do_stretch) {\n"
"    if (!isfinite(p)) return 0.0f;\n"
"    if (!do_stretch) return clamp(p, 0.0f, 1.0f);\n"
"    if (mi >= 0.0f && ma < 0.001f) return clamp(p, 0.0f, 1.0f);\n"
"    float diff = ma - mi;\n"
"    if (diff <= 1e-12f) return clamp(p, 0.0f, 1.0f);\n"
"    return clamp((p - mi) / diff, 0.0f, 1.0f);\n"
"}\n"
"\n"
"kernel void stretch_and_composite_rgba(\n"
"    device const float *prob [[buffer(0)]],\n"
"    device const uint *mm [[buffer(1)]],\n"
"    device const uchar *src [[buffer(2)]],\n"
"    device const uchar *bg [[buffer(3)]],\n"
"    device uchar *out_rgba [[buffer(4)]],\n"
"    device uchar *out_alpha [[buffer(5)]],\n"
"    constant CompositeParams &p [[buffer(6)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;\n"
"    float mi = ordered_to_float(mm[0]);\n"
"    float ma = ordered_to_float(mm[1]);\n"
"    float sy = (float(gid.y) + 0.5f) * (float(p.prob_h) / float(p.dst_h)) - 0.5f;\n"
"    float sx = (float(gid.x) + 0.5f) * (float(p.prob_w) / float(p.dst_w)) - 0.5f;\n"
"    sy = clamp(sy, 0.0f, float(p.prob_h - 1u));\n"
"    sx = clamp(sx, 0.0f, float(p.prob_w - 1u));\n"
"    uint y0 = uint(floor(sy));\n"
"    uint x0 = uint(floor(sx));\n"
"    uint y1 = min(y0 + 1u, p.prob_h - 1u);\n"
"    uint x1 = min(x0 + 1u, p.prob_w - 1u);\n"
"    float wy = sy - float(y0);\n"
"    float wx = sx - float(x0);\n"
"    float v00 = stretch_prob(prob[y0 * p.prob_w + x0], mi, ma, p.stretch);\n"
"    float v01 = stretch_prob(prob[y0 * p.prob_w + x1], mi, ma, p.stretch);\n"
"    float v10 = stretch_prob(prob[y1 * p.prob_w + x0], mi, ma, p.stretch);\n"
"    float v11 = stretch_prob(prob[y1 * p.prob_w + x1], mi, ma, p.stretch);\n"
"    float top = v00 + (v01 - v00) * wx;\n"
"    float bot = v10 + (v11 - v10) * wx;\n"
"    float a = clamp(top + (bot - top) * wy, 0.0f, 1.0f);\n"
"    uchar au = uchar(clamp(rint(a * 255.0f), 0.0f, 255.0f));\n"
"    uint idx = gid.y * p.dst_w + gid.x;\n"
"    if (p.write_alpha) out_alpha[idx] = au;\n"
"    if (p.write_rgba) {\n"
"        uint s_off = idx * p.src_ch;\n"
"        uint o_off = idx * 4u;\n"
"        uchar sr = src[s_off];\n"
"        uchar sg = src[s_off + 1u];\n"
"        uchar sb = src[s_off + 2u];\n"
"        if (p.bg_mode == 0u) {\n"
"            out_rgba[o_off] = sr; out_rgba[o_off+1] = sg; out_rgba[o_off+2] = sb; out_rgba[o_off+3] = au;\n"
"        } else {\n"
"            float br, bgc, bb;\n"
"            if (p.bg_mode == 1u) {\n"
"                br = float((p.bg_rgb >> 16) & 0xFFu);\n"
"                bgc = float((p.bg_rgb >> 8) & 0xFFu);\n"
"                bb = float(p.bg_rgb & 0xFFu);\n"
"            } else {\n"
"                float bsx = (float(gid.x) + 0.5f) * (float(p.bg_w) / float(p.dst_w)) - 0.5f;\n"
"                float bsy = (float(gid.y) + 0.5f) * (float(p.bg_h) / float(p.dst_h)) - 0.5f;\n"
"                br = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 0);\n"
"                bgc = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 1);\n"
"                bb = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 2);\n"
"            }\n"
"            float af = float(au) / 255.0f;\n"
"            float inv = 1.0f - af;\n"
"            out_rgba[o_off]   = uchar(clamp(rint(float(sr) * af + br * inv), 0.0f, 255.0f));\n"
"            out_rgba[o_off+1] = uchar(clamp(rint(float(sg) * af + bgc * inv), 0.0f, 255.0f));\n"
"            out_rgba[o_off+2] = uchar(clamp(rint(float(sb) * af + bb * inv), 0.0f, 255.0f));\n"
"            out_rgba[o_off+3] = 255;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void feather_alpha_h_u8(\n"
"    device const uchar *in_a [[buffer(0)]],\n"
"    device uchar *out_a [[buffer(1)]],\n"
"    constant FeatherParams &p [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.w || gid.y >= p.h) return;\n"
"    int r = int(p.radius);\n"
"    uint sum = 0, cnt = 0;\n"
"    for (int dx = -r; dx <= r; dx++) {\n"
"        int x = clamp(int(gid.x) + dx, 0, int(p.w - 1u));\n"
"        sum += uint(in_a[gid.y * p.w + uint(x)]);\n"
"        cnt++;\n"
"    }\n"
"    out_a[gid.y * p.w + gid.x] = uchar((sum + cnt/2u) / cnt);\n"
"}\n"
"\n"
"kernel void feather_alpha_v_u8(\n"
"    device const uchar *in_a [[buffer(0)]],\n"
"    device uchar *out_a [[buffer(1)]],\n"
"    constant FeatherParams &p [[buffer(2)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.w || gid.y >= p.h) return;\n"
"    int r = int(p.radius);\n"
"    uint sum = 0, cnt = 0;\n"
"    for (int dy = -r; dy <= r; dy++) {\n"
"        int y = clamp(int(gid.y) + dy, 0, int(p.h - 1u));\n"
"        sum += uint(in_a[uint(y) * p.w + gid.x]);\n"
"        cnt++;\n"
"    }\n"
"    out_a[gid.y * p.w + gid.x] = uchar((sum + cnt/2u) / cnt);\n"
"}\n"
"\n"
"kernel void apply_alpha_composite_rgba(\n"
"    device const uchar *alpha [[buffer(0)]],\n"
"    device const uchar *src [[buffer(1)]],\n"
"    device const uchar *bg [[buffer(2)]],\n"
"    device uchar *out_rgba [[buffer(3)]],\n"
"    constant CompositeParams &p [[buffer(4)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;\n"
"    uint idx = gid.y * p.dst_w + gid.x;\n"
"    uchar au = alpha[idx];\n"
"    uint s_off = idx * p.src_ch;\n"
"    uint o_off = idx * 4u;\n"
"    uchar sr = src[s_off], sg = src[s_off + 1u], sb = src[s_off + 2u];\n"
"    if (p.bg_mode == 0u) {\n"
"        out_rgba[o_off] = sr; out_rgba[o_off+1] = sg; out_rgba[o_off+2] = sb; out_rgba[o_off+3] = au;\n"
"    } else {\n"
"        float br, bgc, bb;\n"
"        if (p.bg_mode == 1u) {\n"
"            br = float((p.bg_rgb >> 16) & 0xFFu); bgc = float((p.bg_rgb >> 8) & 0xFFu); bb = float(p.bg_rgb & 0xFFu);\n"
"        } else {\n"
"            float bsx = (float(gid.x) + 0.5f) * (float(p.bg_w) / float(p.dst_w)) - 0.5f;\n"
"            float bsy = (float(gid.y) + 0.5f) * (float(p.bg_h) / float(p.dst_h)) - 0.5f;\n"
"            br = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 0);\n"
"            bgc = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 1);\n"
"            bb = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 2);\n"
"        }\n"
"        float af = float(au) / 255.0f, inv = 1.0f - af;\n"
"        out_rgba[o_off]   = uchar(clamp(rint(float(sr)*af + br*inv), 0.0f, 255.0f));\n"
"        out_rgba[o_off+1] = uchar(clamp(rint(float(sg)*af + bgc*inv), 0.0f, 255.0f));\n"
"        out_rgba[o_off+2] = uchar(clamp(rint(float(sb)*af + bb*inv), 0.0f, 255.0f));\n"
"        out_rgba[o_off+3] = 255;\n"
"    }\n"
"}\n"
"\n"
"// Temporal thumb: 128x72 float4(luma, cb, cr, is_edge_band)\n"
"kernel void temporal_build_thumb(\n"
"    device const uchar *src [[buffer(0)]],\n"
"    device const uchar *key_alpha [[buffer(1)]],\n"
"    device float4 *thumb [[buffer(2)]],\n"
"    constant ThumbParams &p [[buffer(3)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= 128u || gid.y >= 72u) return;\n"
"    uint x0 = (gid.x * p.src_w) / 128u;\n"
"    uint x1 = max(x0 + 1u, ((gid.x + 1u) * p.src_w) / 128u);\n"
"    uint y0 = (gid.y * p.src_h) / 72u;\n"
"    uint y1 = max(y0 + 1u, ((gid.y + 1u) * p.src_h) / 72u);\n"
"    uint step_x = max(1u, (x1 - x0) / 4u);\n"
"    uint step_y = max(1u, (y1 - y0) / 4u);\n"
"    float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f, cnt = 0.0f;\n"
"    uchar amin = 255, amax = 0;\n"
"    for (uint y = y0; y < y1; y += step_y) {\n"
"        for (uint x = x0; x < x1; x += step_x) {\n"
"            uint idx = y * p.src_w + x;\n"
"            uint off = idx * p.src_ch;\n"
"            sum_r += float(src[off]);\n"
"            sum_g += float(src[off + 1u]);\n"
"            sum_b += float(src[off + 2u]);\n"
"            uchar a = key_alpha[idx];\n"
"            amin = min(amin, a); amax = max(amax, a);\n"
"            cnt += 1.0f;\n"
"        }\n"
"    }\n"
"    float inv = 1.0f / (cnt * 255.0f);\n"
"    float r = sum_r * inv, g = sum_g * inv, b = sum_b * inv;\n"
"    float edge = (amax - amin > 15 || (amin > 6 && amax < 249)) ? 1.0f : 0.0f;\n"
"    thumb[gid.y * 128u + gid.x] = float4(r, g, b, edge);\n"
"}\n"
"\n"
"// Temporal diff: compares current frame thumb against saved key_thumb.\n"
"// Outputs stats3 = [mean_abs_diff, edge_band_diff, max_block_diff].\n"
"kernel void temporal_frame_diff(\n"
"    device const uchar *src [[buffer(0)]],\n"
"    device const float4 *key_thumb [[buffer(1)]],\n"
"    device float *stats3 [[buffer(2)]],\n"
"    constant ThumbParams &p [[buffer(3)]],\n"
"    uint tid [[thread_index_in_threadgroup]]) {\n"
"    // Single threadgroup of 144 threads (16x9 blocks of 8x8 thumb cells).\n"
"    threadgroup float s_sum[144];\n"
"    threadgroup float s_esum[144];\n"
"    threadgroup float s_ecnt[144];\n"
"    threadgroup float s_bmax[144];\n"
"    uint bx = tid % 16u;\n"
"    uint by = tid / 16u;\n"
"    float bsum = 0.0f, besum = 0.0f, becnt = 0.0f;\n"
"    for (uint ty = 0; ty < 8u; ty++) {\n"
"        for (uint tx = 0; tx < 8u; tx++) {\n"
"            uint gx = bx * 8u + tx;\n"
"            uint gy = by * 8u + ty;\n"
"            uint x0 = (gx * p.src_w) / 128u;\n"
"            uint x1 = max(x0 + 1u, ((gx + 1u) * p.src_w) / 128u);\n"
"            uint y0 = (gy * p.src_h) / 72u;\n"
"            uint y1 = max(y0 + 1u, ((gy + 1u) * p.src_h) / 72u);\n"
"            uint step_x = max(1u, (x1 - x0) / 4u);\n"
"            uint step_y = max(1u, (y1 - y0) / 4u);\n"
"            float sr = 0.0f, sg = 0.0f, sb = 0.0f, cnt = 0.0f;\n"
"            for (uint y = y0; y < y1; y += step_y) {\n"
"                for (uint x = x0; x < x1; x += step_x) {\n"
"                    uint off = (y * p.src_w + x) * p.src_ch;\n"
"                    sr += float(src[off]); sg += float(src[off+1u]); sb += float(src[off+2u]);\n"
"                    cnt += 1.0f;\n"
"                }\n"
"            }\n"
"            float inv = 1.0f / (cnt * 255.0f);\n"
"            float4 k = key_thumb[gy * 128u + gx];\n"
"            float d = (fabs(sr * inv - k.x) + fabs(sg * inv - k.y) + fabs(sb * inv - k.z)) * (1.0f / 3.0f);\n"
"            bsum += d;\n"
"            if (k.w > 0.5f) { besum += d; becnt += 1.0f; }\n"
"        }\n"
"    }\n"
"    s_sum[tid] = bsum;\n"
"    s_esum[tid] = besum;\n"
"    s_ecnt[tid] = becnt;\n"
"    s_bmax[tid] = bsum * (1.0f / 64.0f);\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0) {\n"
"        float tsum = 0.0f, tesum = 0.0f, tecnt = 0.0f, tmax = 0.0f;\n"
"        for (uint i = 0; i < 144u; i++) {\n"
"            tsum += s_sum[i]; tesum += s_esum[i]; tecnt += s_ecnt[i];\n"
"            tmax = max(tmax, s_bmax[i]);\n"
"        }\n"
"        stats3[0] = tsum * (1.0f / float(128u * 72u));\n"
"        stats3[1] = (tecnt > 0.0f) ? (tesum / tecnt) : stats3[0];\n"
"        stats3[2] = tmax;\n"
"    }\n"
"}\n"
"\n"
"// Temporal delta refine: reuses key alpha in flat interior/background, warps + bilateral edge-refines boundary band.\n"
"kernel void temporal_edge_refine(\n"
"    device const uchar *cur_src [[buffer(0)]],\n"
"    device const uchar *key_src [[buffer(1)]],\n"
"    device const uchar *key_alpha [[buffer(2)]],\n"
"    device const uchar *bg [[buffer(3)]],\n"
"    device uchar *out_rgba [[buffer(4)]],\n"
"    device uchar *out_alpha [[buffer(5)]],\n"
"    constant RefineParams &p [[buffer(6)]],\n"
"    uint2 gid [[thread_position_in_grid]]) {\n"
"    if (gid.x >= p.src_w || gid.y >= p.src_h) return;\n"
"    uint idx = gid.y * p.src_w + gid.x;\n"
"    uchar a_center = key_alpha[idx];\n"
"    // Check if near boundary in a +-3 px cross\n"
"    uchar amin = a_center, amax = a_center;\n"
"    for (int d = -4; d <= 4; d += 2) {\n"
"        int xx = clamp(int(gid.x) + d, 0, int(p.src_w - 1u));\n"
"        int yy = clamp(int(gid.y) + d, 0, int(p.src_h - 1u));\n"
"        uchar ax = key_alpha[gid.y * p.src_w + uint(xx)];\n"
"        uchar ay = key_alpha[uint(yy) * p.src_w + gid.x];\n"
"        amin = min(amin, min(ax, ay));\n"
"        amax = max(amax, max(ax, ay));\n"
"    }\n"
"    uchar au = a_center;\n"
"    uint cur_off = idx * p.src_ch;\n"
"    float cr = float(cur_src[cur_off]);\n"
"    float cg = float(cur_src[cur_off + 1u]);\n"
"    float cb = float(cur_src[cur_off + 2u]);\n"
"    if (amax - amin > 10 || (a_center > 4 && a_center < 251)) {\n"
"        // Joint bilateral warp: weight key_alpha neighbors by RGB similarity to current pixel.\n"
"        float wsum = 0.0f, asum = 0.0f;\n"
"        constexpr float inv_col_var = 1.0f / (2.0f * 26.0f * 26.0f);\n"
"        constexpr float inv_spa_var = 1.0f / (2.0f * 2.5f * 2.5f);\n"
"        for (int dy = -3; dy <= 3; dy++) {\n"
"            int y = clamp(int(gid.y) + dy, 0, int(p.src_h - 1u));\n"
"            for (int dx = -3; dx <= 3; dx++) {\n"
"                int x = clamp(int(gid.x) + dx, 0, int(p.src_w - 1u));\n"
"                uint kidx = uint(y) * p.src_w + uint(x);\n"
"                uint koff = kidx * p.src_ch;\n"
"                float dr = float(key_src[koff]) - cr;\n"
"                float dg = float(key_src[koff + 1u]) - cg;\n"
"                float db = float(key_src[koff + 2u]) - cb;\n"
"                float cdist2 = dr*dr + dg*dg + db*db;\n"
"                float sdist2 = float(dx*dx + dy*dy);\n"
"                float w = exp(-(cdist2 * inv_col_var + sdist2 * inv_spa_var));\n"
"                wsum += w;\n"
"                asum += w * float(key_alpha[kidx]);\n"
"            }\n"
"        }\n"
"        if (wsum > 1e-6f) {\n"
"            au = uchar(clamp(rint(asum / wsum), 0.0f, 255.0f));\n"
"        }\n"
"    }\n"
"    if (p.write_alpha) out_alpha[idx] = au;\n"
"    if (p.write_rgba) {\n"
"        uint o_off = idx * 4u;\n"
"        if (p.bg_mode == 0u) {\n"
"            out_rgba[o_off] = uchar(cr); out_rgba[o_off+1] = uchar(cg); out_rgba[o_off+2] = uchar(cb); out_rgba[o_off+3] = au;\n"
"        } else {\n"
"            float br, bgc, bb;\n"
"            if (p.bg_mode == 1u) {\n"
"                br = float((p.bg_rgb >> 16) & 0xFFu); bgc = float((p.bg_rgb >> 8) & 0xFFu); bb = float(p.bg_rgb & 0xFFu);\n"
"            } else {\n"
"                float bsx = (float(gid.x) + 0.5f) * (float(p.bg_w) / float(p.src_w)) - 0.5f;\n"
"                float bsy = (float(gid.y) + 0.5f) * (float(p.bg_h) / float(p.src_h)) - 0.5f;\n"
"                br = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 0);\n"
"                bgc = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 1);\n"
"                bb = sample_src_ch(bg, p.bg_w, p.bg_h, 4u, bsx, bsy, 2);\n"
"            }\n"
"            float af = float(au) / 255.0f, inv = 1.0f - af;\n"
"            out_rgba[o_off]   = uchar(clamp(rint(cr*af + br*inv), 0.0f, 255.0f));\n"
"            out_rgba[o_off+1] = uchar(clamp(rint(cg*af + bgc*inv), 0.0f, 255.0f));\n"
"            out_rgba[o_off+2] = uchar(clamp(rint(cb*af + bb*inv), 0.0f, 255.0f));\n"
"            out_rgba[o_off+3] = 255;\n"
"        }\n"
"    }\n"
"}\n";

struct RmbgMetalEngine {
    int fd;
    void *mapped_ptr;
    size_t mapped_len;

    RmbgHeader header;
    RmbgSlotDesc *slots;
    RmbgTensorDesc *tensors;
    RmbgOpDesc *ops;
    uint64_t arena_bytes;
    int32_t final_slot;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLBuffer> weights_buf;
    NSMutableArray<id<MTLBuffer>> *slot_bufs;

    // Staging / utility buffers
    id<MTLBuffer> minmax_buf;
    id<MTLBuffer> stats_buf;
    id<MTLBuffer> src_buf;
    size_t src_cap;
    id<MTLBuffer> bg_buf;
    size_t bg_cap;
    id<MTLBuffer> out_rgba_buf;
    size_t out_rgba_cap;
    id<MTLBuffer> out_alpha_buf;
    size_t out_alpha_cap;
    id<MTLBuffer> tmp_alpha_buf;
    size_t tmp_alpha_cap;

    // Temporal keyframe cache
    id<MTLBuffer> key_thumb_buf;
    id<MTLBuffer> key_src_buf;
    size_t key_src_cap;
    id<MTLBuffer> key_alpha_buf;
    size_t key_alpha_cap;
    uint32_t key_w, key_h, key_ch;
    int has_keyframe;

    // Pipelines
    id<MTLComputePipelineState> pso_preprocess;
    id<MTLComputePipelineState> pso_conv_in;
    id<MTLComputePipelineState> pso_conv_sg;
    id<MTLComputePipelineState> pso_conv_out1;
    id<MTLComputePipelineState> pso_maxpool;
    id<MTLComputePipelineState> pso_upsample_v4;
    id<MTLComputePipelineState> pso_upsample_s;
    id<MTLComputePipelineState> pso_concat;
    id<MTLComputePipelineState> pso_add;
    id<MTLComputePipelineState> pso_reset_mm;
    id<MTLComputePipelineState> pso_sigmoid_mm;
    id<MTLComputePipelineState> pso_composite;
    id<MTLComputePipelineState> pso_feather_h;
    id<MTLComputePipelineState> pso_feather_v;
    id<MTLComputePipelineState> pso_apply_comp;
    id<MTLComputePipelineState> pso_build_thumb;
    id<MTLComputePipelineState> pso_frame_diff;
    id<MTLComputePipelineState> pso_edge_refine;

    char last_err[512];
};

static void set_err(char *buf, size_t cap, const char *msg) {
    if (!buf || cap == 0 || !msg) return;
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1;
    memcpy(buf, msg, n);
    buf[n] = 0;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, char *err_out, size_t err_cap) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        snprintf(err_out, err_cap, "missing Metal function: %s", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        snprintf(err_out, err_cap, "pipeline %s failed: %s", [name UTF8String],
                 err ? [[err localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    return pso;
}

static id<MTLBuffer> ensure_shared_buf(id<MTLDevice> dev, id<MTLBuffer> __strong *slot, size_t *cap, size_t need) {
    if (need == 0) need = 16;
    if (*slot && *cap >= need) return *slot;
    size_t alloc = align_up_u64(need, 4096);
    id<MTLBuffer> nb = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    if (!nb) return nil;
    *slot = nb;
    *cap = alloc;
    return nb;
}

int32_t rmbg_metal_smoke_test(uint8_t *out_buf, size_t out_cap, float *out_sum) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) return -1;
        const char *name = [[device name] UTF8String];
        if (!name) name = "unknown";
        if (out_buf && out_cap > 0) {
            size_t n = strlen(name);
            if (n >= out_cap) n = out_cap - 1;
            memcpy(out_buf, name, n);
            out_buf[n] = 0;
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalSource];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:[[MTLCompileOptions alloc] init] error:&err];
        if (!lib) return -2;
        id<MTLFunction> fn = [lib newFunctionWithName:@"fp16_add_one"];
        if (!fn) return -3;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return -4;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) return -5;
        _Float16 va = (_Float16)1.5f, vb = (_Float16)2.25f, vc = (_Float16)0.0f;
        id<MTLBuffer> ba = [device newBufferWithBytes:&va length:2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [device newBufferWithBytes:&vb length:2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [device newBufferWithBytes:&vc length:2 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bc offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -7;
        if (out_sum) *out_sum = (float)(*((const _Float16 *)[bc contents]));
        return 0;
    }
}

int32_t rmbg_metal_open(
    const uint8_t *weights_path_utf8,
    size_t path_len,
    uint64_t *out_handle,
    uint8_t *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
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
        long page_sz = sysconf(_SC_PAGESIZE);
        if (page_sz <= 0) page_sz = RMBG_PAGE_SIZE;
        if ((flen % (size_t)page_sz) != 0) {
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

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            munmap(map, flen); close(fd);
            set_err((char *)err_buf, err_cap, "no Metal device");
            return -13;
        }
        id<MTLBuffer> wbuf = [dev newBufferWithBytesNoCopy:map length:flen options:MTLResourceStorageModeShared deallocator:nil];
        if (!wbuf) {
            munmap(map, flen); close(fd);
            set_err((char *)err_buf, err_cap, "newBufferWithBytesNoCopy failed");
            return -14;
        }

        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:kMetalSource];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            set_err((char *)err_buf, err_cap, err ? [[err localizedDescription] UTF8String] : "MSL compile failed");
            munmap(map, flen); close(fd);
            return -15;
        }

        RmbgMetalEngine *eng = (RmbgMetalEngine *)calloc(1, sizeof(RmbgMetalEngine));
        if (!eng) {
            munmap(map, flen); close(fd);
            set_err((char *)err_buf, err_cap, "oom engine");
            return -16;
        }
        eng->fd = fd;
        eng->mapped_ptr = map;
        eng->mapped_len = flen;
        eng->header = hdr;
        eng->slots = (RmbgSlotDesc *)malloc((size_t)hdr.num_slots * sizeof(RmbgSlotDesc));
        eng->tensors = (RmbgTensorDesc *)malloc((size_t)hdr.tensor_count * sizeof(RmbgTensorDesc));
        eng->ops = (RmbgOpDesc *)malloc((size_t)hdr.op_count * sizeof(RmbgOpDesc));
        memcpy(eng->slots, slots_p, (size_t)hdr.num_slots * sizeof(RmbgSlotDesc));
        memcpy(eng->tensors, tensors_p, (size_t)hdr.tensor_count * sizeof(RmbgTensorDesc));
        memcpy(eng->ops, ops_p, (size_t)hdr.op_count * sizeof(RmbgOpDesc));
        eng->final_slot = eng->ops[hdr.op_count - 1].out_slot;
        eng->device = dev;
        eng->queue = [dev newCommandQueue];
        eng->library = lib;
        eng->weights_buf = wbuf;
        eng->slot_bufs = [[NSMutableArray alloc] initWithCapacity:hdr.num_slots];

        uint64_t arena = 0;
        for (uint32_t i = 0; i < hdr.num_slots; i++) {
            uint64_t sz = align_up_u64(eng->slots[i].max_bytes, 64);
            id<MTLBuffer> sb = [dev newBufferWithLength:(NSUInteger)sz options:MTLResourceStorageModePrivate];
            if (!sb) {
                rmbg_metal_close((uint64_t)(uintptr_t)eng);
                set_err((char *)err_buf, err_cap, "slot buffer alloc failed");
                return -17;
            }
            [eng->slot_bufs addObject:sb];
            arena += sz;
        }
        eng->arena_bytes = arena;
        eng->minmax_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
        eng->stats_buf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        eng->key_thumb_buf = [dev newBufferWithLength:(THUMB_W * THUMB_H * sizeof(float) * 4) options:MTLResourceStorageModePrivate];

        char perr[256] = {0};
        eng->pso_preprocess = make_pso(dev, lib, @"preprocess_rgb_to_nhwc_fp16", perr, sizeof(perr));
        if (!eng->pso_preprocess) goto pso_fail;
        eng->pso_conv_in = make_pso(dev, lib, @"conv2d_in_3ch_fp16", perr, sizeof(perr));
        if (!eng->pso_conv_in) goto pso_fail;
        eng->pso_conv_sg = make_pso(dev, lib, @"conv2d_simdgroup_fp16", perr, sizeof(perr));
        if (!eng->pso_conv_sg) goto pso_fail;
        eng->pso_conv_out1 = make_pso(dev, lib, @"conv2d_out_1ch_fp16", perr, sizeof(perr));
        if (!eng->pso_conv_out1) goto pso_fail;
        eng->pso_maxpool = make_pso(dev, lib, @"maxpool2d_2x2_fp16", perr, sizeof(perr));
        if (!eng->pso_maxpool) goto pso_fail;
        eng->pso_upsample_v4 = make_pso(dev, lib, @"upsample_bilinear_fp16_vec4", perr, sizeof(perr));
        if (!eng->pso_upsample_v4) goto pso_fail;
        eng->pso_upsample_s = make_pso(dev, lib, @"upsample_bilinear_fp16_scalar", perr, sizeof(perr));
        if (!eng->pso_upsample_s) goto pso_fail;
        eng->pso_concat = make_pso(dev, lib, @"concat_channels_fp16", perr, sizeof(perr));
        if (!eng->pso_concat) goto pso_fail;
        eng->pso_add = make_pso(dev, lib, @"add_fp16", perr, sizeof(perr));
        if (!eng->pso_add) goto pso_fail;
        eng->pso_reset_mm = make_pso(dev, lib, @"reset_minmax", perr, sizeof(perr));
        if (!eng->pso_reset_mm) goto pso_fail;
        eng->pso_sigmoid_mm = make_pso(dev, lib, @"sigmoid_and_minmax", perr, sizeof(perr));
        if (!eng->pso_sigmoid_mm) goto pso_fail;
        eng->pso_composite = make_pso(dev, lib, @"stretch_and_composite_rgba", perr, sizeof(perr));
        if (!eng->pso_composite) goto pso_fail;
        eng->pso_feather_h = make_pso(dev, lib, @"feather_alpha_h_u8", perr, sizeof(perr));
        if (!eng->pso_feather_h) goto pso_fail;
        eng->pso_feather_v = make_pso(dev, lib, @"feather_alpha_v_u8", perr, sizeof(perr));
        if (!eng->pso_feather_v) goto pso_fail;
        eng->pso_apply_comp = make_pso(dev, lib, @"apply_alpha_composite_rgba", perr, sizeof(perr));
        if (!eng->pso_apply_comp) goto pso_fail;
        eng->pso_build_thumb = make_pso(dev, lib, @"temporal_build_thumb", perr, sizeof(perr));
        if (!eng->pso_build_thumb) goto pso_fail;
        eng->pso_frame_diff = make_pso(dev, lib, @"temporal_frame_diff", perr, sizeof(perr));
        if (!eng->pso_frame_diff) goto pso_fail;
        eng->pso_edge_refine = make_pso(dev, lib, @"temporal_edge_refine", perr, sizeof(perr));
        if (!eng->pso_edge_refine) goto pso_fail;

        *out_handle = (uint64_t)(uintptr_t)eng;
        return 0;

    pso_fail:
        set_err((char *)err_buf, err_cap, perr);
        rmbg_metal_close((uint64_t)(uintptr_t)eng);
        return -18;
    }
}

void rmbg_metal_close(uint64_t handle) {
    if (!handle) return;
    @autoreleasepool {
        RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
        eng->slot_bufs = nil;
        eng->weights_buf = nil;
        eng->library = nil;
        eng->queue = nil;
        eng->device = nil;
        eng->minmax_buf = nil;
        eng->stats_buf = nil;
        eng->src_buf = nil;
        eng->bg_buf = nil;
        eng->out_rgba_buf = nil;
        eng->out_alpha_buf = nil;
        eng->tmp_alpha_buf = nil;
        eng->key_thumb_buf = nil;
        eng->key_src_buf = nil;
        eng->key_alpha_buf = nil;
        free(eng->slots);
        free(eng->tensors);
        free(eng->ops);
        if (eng->mapped_ptr && eng->mapped_len > 0) {
            munmap(eng->mapped_ptr, eng->mapped_len);
        }
        if (eng->fd >= 0) close(eng->fd);
        free(eng);
    }
}

int32_t rmbg_metal_device_name(uint64_t handle, uint8_t *out_buf, size_t out_cap) {
    if (!handle || !out_buf || out_cap == 0) return -1;
    @autoreleasepool {
        RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
        const char *n = [[eng->device name] UTF8String];
        if (!n) n = "unknown";
        size_t len = strlen(n);
        if (len >= out_cap) len = out_cap - 1;
        memcpy(out_buf, n, len);
        out_buf[len] = 0;
        return (int32_t)len;
    }
}

int32_t rmbg_metal_info(uint64_t handle, uint32_t *out_meta5, uint64_t *out_bytes2) {
    if (!handle) return -1;
    RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
    if (out_meta5) {
        out_meta5[0] = eng->header.input_w;
        out_meta5[1] = eng->header.input_h;
        out_meta5[2] = eng->header.op_count;
        out_meta5[3] = eng->header.tensor_count;
        out_meta5[4] = eng->header.num_slots;
    }
    if (out_bytes2) {
        out_bytes2[0] = (uint64_t)eng->mapped_len;
        out_bytes2[1] = eng->arena_bytes;
    }
    return 0;
}

int32_t rmbg_metal_last_error(uint64_t handle, uint8_t *out_buf, size_t out_cap) {
    if (!handle || !out_buf || out_cap == 0) return 0;
    RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
    size_t len = strlen(eng->last_err);
    if (len >= out_cap) len = out_cap - 1;
    memcpy(out_buf, eng->last_err, len);
    out_buf[len] = 0;
    return (int32_t)len;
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
    uint32_t save_as_keyframe,
    uint8_t *out_rgba,
    uint64_t out_rgba_cap,
    uint8_t *out_alpha,
    uint64_t out_alpha_cap,
    float *out_gpu_ms
) {
    @autoreleasepool {
        if (!handle || !src_pixels || src_w == 0 || src_h == 0 || (src_ch != 3 && src_ch != 4)) return -1;
        RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
        eng->last_err[0] = 0;

        size_t src_bytes = (size_t)src_w * (size_t)src_h * (size_t)src_ch;
        size_t pix_count = (size_t)src_w * (size_t)src_h;
        size_t rgba_bytes = pix_count * 4u;
        if (out_rgba_cap == 0) out_rgba = NULL;
        else if (out_rgba && out_rgba_cap < rgba_bytes) return -20;
        if (out_alpha_cap == 0) out_alpha = NULL;
        else if (out_alpha && out_alpha_cap < pix_count) return -21;

        id<MTLBuffer> sbuf = ensure_shared_buf(eng->device, &eng->src_buf, &eng->src_cap, src_bytes);
        if (!sbuf) return -2;
        memcpy([sbuf contents], src_pixels, src_bytes);

        id<MTLBuffer> bbuf = eng->bg_buf;
        if (bg_mode == 2 && bg_rgba && bg_w > 0 && bg_h > 0) {
            size_t bg_bytes = (size_t)bg_w * (size_t)bg_h * 4u;
            bbuf = ensure_shared_buf(eng->device, &eng->bg_buf, &eng->bg_cap, bg_bytes);
            if (!bbuf) return -3;
            memcpy([bbuf contents], bg_rgba, bg_bytes);
        } else {
            bbuf = ensure_shared_buf(eng->device, &eng->bg_buf, &eng->bg_cap, 16);
        }

        id<MTLBuffer> out_r = ensure_shared_buf(eng->device, &eng->out_rgba_buf, &eng->out_rgba_cap, out_rgba ? rgba_bytes : 16);
        id<MTLBuffer> out_a = ensure_shared_buf(eng->device, &eng->out_alpha_buf, &eng->out_alpha_cap,
                                                (out_alpha || feather_radius > 0 || save_as_keyframe) ? pix_count : 16);
        id<MTLBuffer> tmp_a = (feather_radius > 0)
            ? ensure_shared_buf(eng->device, &eng->tmp_alpha_buf, &eng->tmp_alpha_cap, pix_count)
            : out_a;
        if (!out_r || !out_a || !tmp_a) return -4;

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 1. Preprocess input -> slot 0
        PreprocessParams pp;
        pp.src_w = src_w; pp.src_h = src_h; pp.src_ch = src_ch;
        pp.dst_w = eng->header.input_w; pp.dst_h = eng->header.input_h;
        pp.mean[0] = eng->header.norm_mean[0];
        pp.mean[1] = eng->header.norm_mean[1];
        pp.mean[2] = eng->header.norm_mean[2];
        pp.std[0] = eng->header.norm_std[0];
        pp.std[1] = eng->header.norm_std[1];
        pp.std[2] = eng->header.norm_std[2];
        // Compute max_px matching rembg normalize()
        uint8_t max_px = 0;
        for (size_t i = 0; i < src_bytes; i++) {
            if (src_ch == 4 && (i & 3) == 3) continue;
            if (src_pixels[i] > max_px) max_px = src_pixels[i];
            if (max_px == 255) break;
        }
        pp.max_px_inv = (max_px > 0) ? (1.0f / (float)max_px) : 0.0f;

        [enc setComputePipelineState:eng->pso_preprocess];
        [enc setBuffer:sbuf offset:0 atIndex:0];
        [enc setBuffer:eng->slot_bufs[0] offset:0 atIndex:1];
        [enc setBytes:&pp length:sizeof(pp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(pp.dst_w, pp.dst_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        // 2. Run all graph ops in single encoder with buffer memory barriers
        for (uint32_t i = 0; i < eng->header.op_count; i++) {
            const RmbgOpDesc *op = &eng->ops[i];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (op->op_type == OP_CONV2D) {
                const RmbgTensorDesc *wt = &eng->tensors[op->w_tensor];
                const RmbgTensorDesc *bt = &eng->tensors[op->b_tensor];
                ConvParams cp;
                cp.h_in = op->h_in; cp.w_in = op->w_in; cp.c_in = op->c_in;
                cp.h_out = op->h_out; cp.w_out = op->w_out; cp.c_out = op->c_out;
                cp.kh = op->kh; cp.kw = op->kw; cp.sh = op->sh; cp.sw = op->sw;
                cp.ph = op->ph; cp.pw = op->pw; cp.dh = op->dh; cp.dw = op->dw;
                cp.n_pad = (op->flags & (FLAG_CONV_IN_4CH | FLAG_CONV_OUT_1CH)) ? op->c_out : wt->dims[1];
                cp.fuse_relu = (op->flags & FLAG_FUSE_RELU) ? 1u : 0u;

                if (op->flags & FLAG_CONV_IN_4CH) {
                    [enc setComputePipelineState:eng->pso_conv_in];
                    [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                    [enc setBuffer:eng->weights_buf offset:(NSUInteger)wt->offset atIndex:1];
                    [enc setBuffer:eng->weights_buf offset:(NSUInteger)bt->offset atIndex:2];
                    [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(op->c_out >> 2, op->w_out, op->h_out)
                   threadsPerThreadgroup:MTLSizeMake(16, 4, 4)];
                } else if (op->flags & FLAG_CONV_OUT_1CH) {
                    [enc setComputePipelineState:eng->pso_conv_out1];
                    [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                    [enc setBuffer:eng->weights_buf offset:(NSUInteger)wt->offset atIndex:1];
                    [enc setBuffer:eng->weights_buf offset:(NSUInteger)bt->offset atIndex:2];
                    [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(op->w_out, op->h_out, 1)
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                } else {
                    [enc setComputePipelineState:eng->pso_conv_sg];
                    [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                    [enc setBuffer:eng->weights_buf offset:(NSUInteger)wt->offset atIndex:1];
                    [enc setBuffer:eng->weights_buf offset:(NSUInteger)bt->offset atIndex:2];
                    [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:3];
                    [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                    uint32_t M = (uint32_t)op->h_out * (uint32_t)op->w_out;
                    uint32_t tg_x = (op->c_out + 31u) / 32u;
                    uint32_t tg_y = (M + 31u) / 32u;
                    [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else if (op->op_type == OP_MAXPOOL2D) {
                ElemParams ep = {op->h_in, op->w_in, op->c_in, op->h_out, op->w_out, 0, op->flags};
                [enc setComputePipelineState:eng->pso_maxpool];
                [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                uint32_t c4 = op->c_in >> 2;
                [enc dispatchThreads:MTLSizeMake(c4, op->w_out, op->h_out)
               threadsPerThreadgroup:MTLSizeMake(MIN(c4, 16u), MIN((uint32_t)op->w_out, 4u), MIN((uint32_t)op->h_out, 4u))];
            } else if (op->op_type == OP_UPSAMPLE_BILINEAR) {
                ElemParams ep = {op->h_in, op->w_in, op->c_in, op->h_out, op->w_out, 0, op->flags};
                if ((op->c_in & 3u) == 0u) {
                    uint32_t c4 = op->c_in >> 2;
                    [enc setComputePipelineState:eng->pso_upsample_v4];
                    [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                    [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:1];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(c4, op->w_out, op->h_out)
                   threadsPerThreadgroup:MTLSizeMake(MIN(c4, 16u), MIN((uint32_t)op->w_out, 4u), MIN((uint32_t)op->h_out, 4u))];
                } else {
                    [enc setComputePipelineState:eng->pso_upsample_s];
                    [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                    [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:1];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(op->c_in, op->w_out, op->h_out)
                   threadsPerThreadgroup:MTLSizeMake(1, 16, 16)];
                }
            } else if (op->op_type == OP_CONCAT) {
                ElemParams ep = {op->h_in, op->w_in, op->c_in, op->h_out, op->w_out, op->in1_c, op->flags};
                uint32_t co4 = op->c_out >> 2;
                uint32_t M = (uint32_t)op->h_out * (uint32_t)op->w_out;
                [enc setComputePipelineState:eng->pso_concat];
                [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                [enc setBuffer:eng->slot_bufs[op->in1_slot] offset:0 atIndex:1];
                [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(co4, M, 1)
               threadsPerThreadgroup:MTLSizeMake(MIN(co4, 32u), MIN(M, 8u), 1)];
            } else if (op->op_type == OP_ADD) {
                ElemParams ep = {op->h_in, op->w_in, op->c_in, op->h_out, op->w_out, 0, op->flags};
                uint32_t total = ((uint32_t)op->h_out * (uint32_t)op->w_out * (uint32_t)op->c_in) >> 2;
                [enc setComputePipelineState:eng->pso_add];
                [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                [enc setBuffer:eng->slot_bufs[op->in1_slot] offset:0 atIndex:1];
                [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (op->op_type == OP_SIGMOID) {
                uint32_t count = (uint32_t)op->h_out * (uint32_t)op->w_out * (uint32_t)op->c_out;
                [enc setComputePipelineState:eng->pso_reset_mm];
                [enc setBuffer:eng->minmax_buf offset:0 atIndex:0];
                [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:eng->pso_sigmoid_mm];
                [enc setBuffer:eng->slot_bufs[op->in0_slot] offset:0 atIndex:0];
                [enc setBuffer:eng->slot_bufs[op->out_slot] offset:0 atIndex:1];
                [enc setBuffer:eng->minmax_buf offset:0 atIndex:2];
                [enc setBytes:&count length:sizeof(count) atIndex:3];
                uint32_t ntg = (count + 255u) / 256u;
                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 3. Stretch + upsample + composite
        uint32_t need_alpha = (out_alpha != NULL || feather_radius > 0 || save_as_keyframe != 0) ? 1u : 0u;
        uint32_t need_rgba_now = (out_rgba != NULL && feather_radius == 0) ? 1u : 0u;
        CompositeParams cmp;
        cmp.prob_w = eng->header.input_w; cmp.prob_h = eng->header.input_h;
        cmp.dst_w = src_w; cmp.dst_h = src_h;
        cmp.src_ch = src_ch;
        cmp.bg_mode = bg_mode; cmp.bg_rgb = bg_rgb_packed;
        cmp.bg_w = bg_w; cmp.bg_h = bg_h;
        cmp.write_rgba = need_rgba_now;
        cmp.write_alpha = need_alpha;
        cmp.stretch = 1u;

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:eng->pso_composite];
        [enc setBuffer:eng->slot_bufs[eng->final_slot] offset:0 atIndex:0];
        [enc setBuffer:eng->minmax_buf offset:0 atIndex:1];
        [enc setBuffer:sbuf offset:0 atIndex:2];
        [enc setBuffer:bbuf offset:0 atIndex:3];
        [enc setBuffer:out_r offset:0 atIndex:4];
        [enc setBuffer:out_a offset:0 atIndex:5];
        [enc setBytes:&cmp length:sizeof(cmp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        if (feather_radius > 0) {
            FeatherParams fp = {src_w, src_h, feather_radius};
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:eng->pso_feather_h];
            [enc setBuffer:out_a offset:0 atIndex:0];
            [enc setBuffer:tmp_a offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:eng->pso_feather_v];
            [enc setBuffer:tmp_a offset:0 atIndex:0];
            [enc setBuffer:out_a offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            if (out_rgba) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:eng->pso_apply_comp];
                [enc setBuffer:out_a offset:0 atIndex:0];
                [enc setBuffer:sbuf offset:0 atIndex:1];
                [enc setBuffer:bbuf offset:0 atIndex:2];
                [enc setBuffer:out_r offset:0 atIndex:3];
                [enc setBytes:&cmp length:sizeof(cmp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
        }

        if (save_as_keyframe) {
            ThumbParams tp = {src_w, src_h, src_ch};
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:eng->pso_build_thumb];
            [enc setBuffer:sbuf offset:0 atIndex:0];
            [enc setBuffer:out_a offset:0 atIndex:1];
            [enc setBuffer:eng->key_thumb_buf offset:0 atIndex:2];
            [enc setBytes:&tp length:sizeof(tp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(THUMB_W, THUMB_H, 1) threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
        }

        [enc endEncoding];

        if (save_as_keyframe) {
            id<MTLBuffer> ks = ensure_shared_buf(eng->device, &eng->key_src_buf, &eng->key_src_cap, src_bytes);
            id<MTLBuffer> ka = ensure_shared_buf(eng->device, &eng->key_alpha_buf, &eng->key_alpha_cap, pix_count);
            if (!ks || !ka) return -5;
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:sbuf sourceOffset:0 toBuffer:ks destinationOffset:0 size:src_bytes];
            [bl copyFromBuffer:out_a sourceOffset:0 toBuffer:ka destinationOffset:0 size:pix_count];
            [bl endEncoding];
            eng->key_w = src_w; eng->key_h = src_h; eng->key_ch = src_ch;
            eng->has_keyframe = 1;
        }

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError *e = [cb error];
            set_err(eng->last_err, sizeof(eng->last_err), e ? [[e localizedDescription] UTF8String] : "GPU execution failed");
            return -6;
        }
        if (out_gpu_ms) {
            *out_gpu_ms = (float)(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
        }
        if (out_rgba) memcpy(out_rgba, [out_r contents], rgba_bytes);
        if (out_alpha) memcpy(out_alpha, [out_a contents], pix_count);
        return 0;
    }
}

int32_t rmbg_metal_video_diff(
    uint64_t handle,
    const uint8_t *src_pixels,
    uint32_t src_w,
    uint32_t src_h,
    uint32_t src_ch,
    float *out_stats3,
    float *out_gpu_ms
) {
    @autoreleasepool {
        if (!handle || !src_pixels || !out_stats3) return -1;
        RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
        if (!eng->has_keyframe || eng->key_w != src_w || eng->key_h != src_h || eng->key_ch != src_ch) {
            return -2;
        }
        size_t src_bytes = (size_t)src_w * (size_t)src_h * (size_t)src_ch;
        id<MTLBuffer> sbuf = ensure_shared_buf(eng->device, &eng->src_buf, &eng->src_cap, src_bytes);
        if (!sbuf) return -3;
        memcpy([sbuf contents], src_pixels, src_bytes);

        ThumbParams tp = {src_w, src_h, src_ch};
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng->pso_frame_diff];
        [enc setBuffer:sbuf offset:0 atIndex:0];
        [enc setBuffer:eng->key_thumb_buf offset:0 atIndex:1];
        [enc setBuffer:eng->stats_buf offset:0 atIndex:2];
        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(NUM_BLOCKS, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -4;
        memcpy(out_stats3, [eng->stats_buf contents], 3 * sizeof(float));
        if (out_gpu_ms) {
            *out_gpu_ms = (float)(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
        }
        return 0;
    }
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
    uint8_t *out_rgba,
    uint64_t out_rgba_cap,
    uint8_t *out_alpha,
    uint64_t out_alpha_cap,
    float *out_gpu_ms
) {
    @autoreleasepool {
        if (!handle || !src_pixels) return -1;
        RmbgMetalEngine *eng = (RmbgMetalEngine *)(uintptr_t)handle;
        if (!eng->has_keyframe || eng->key_w != src_w || eng->key_h != src_h || eng->key_ch != src_ch) return -2;

        size_t src_bytes = (size_t)src_w * (size_t)src_h * (size_t)src_ch;
        size_t pix_count = (size_t)src_w * (size_t)src_h;
        size_t rgba_bytes = pix_count * 4u;
        if (out_rgba_cap == 0) out_rgba = NULL;
        else if (out_rgba && out_rgba_cap < rgba_bytes) return -20;
        if (out_alpha_cap == 0) out_alpha = NULL;
        else if (out_alpha && out_alpha_cap < pix_count) return -21;

        id<MTLBuffer> sbuf = ensure_shared_buf(eng->device, &eng->src_buf, &eng->src_cap, src_bytes);
        if (!sbuf) return -3;
        memcpy([sbuf contents], src_pixels, src_bytes);

        id<MTLBuffer> bbuf = eng->bg_buf;
        if (bg_mode == 2 && bg_rgba && bg_w > 0 && bg_h > 0) {
            size_t bg_bytes = (size_t)bg_w * (size_t)bg_h * 4u;
            bbuf = ensure_shared_buf(eng->device, &eng->bg_buf, &eng->bg_cap, bg_bytes);
            if (!bbuf) return -4;
            memcpy([bbuf contents], bg_rgba, bg_bytes);
        } else {
            bbuf = ensure_shared_buf(eng->device, &eng->bg_buf, &eng->bg_cap, 16);
        }

        id<MTLBuffer> out_r = ensure_shared_buf(eng->device, &eng->out_rgba_buf, &eng->out_rgba_cap, out_rgba ? rgba_bytes : 16);
        id<MTLBuffer> out_a = ensure_shared_buf(eng->device, &eng->out_alpha_buf, &eng->out_alpha_cap,
                                                (out_alpha || feather_radius > 0) ? pix_count : 16);
        id<MTLBuffer> tmp_a = (feather_radius > 0)
            ? ensure_shared_buf(eng->device, &eng->tmp_alpha_buf, &eng->tmp_alpha_cap, pix_count)
            : out_a;

        RefineParams rp = {
            src_w, src_h, src_ch, bg_mode, bg_rgb_packed, bg_w, bg_h,
            (out_rgba != NULL && feather_radius == 0) ? 1u : 0u,
            (out_alpha != NULL || feather_radius > 0) ? 1u : 0u
        };

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:eng->pso_edge_refine];
        [enc setBuffer:sbuf offset:0 atIndex:0];
        [enc setBuffer:eng->key_src_buf offset:0 atIndex:1];
        [enc setBuffer:eng->key_alpha_buf offset:0 atIndex:2];
        [enc setBuffer:bbuf offset:0 atIndex:3];
        [enc setBuffer:out_r offset:0 atIndex:4];
        [enc setBuffer:out_a offset:0 atIndex:5];
        [enc setBytes:&rp length:sizeof(rp) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        if (feather_radius > 0) {
            FeatherParams fp = {src_w, src_h, feather_radius};
            CompositeParams cmp = {src_w, src_h, src_w, src_h, src_ch, bg_mode, bg_rgb_packed, bg_w, bg_h, 1, 0, 0};
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:eng->pso_feather_h];
            [enc setBuffer:out_a offset:0 atIndex:0];
            [enc setBuffer:tmp_a offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:eng->pso_feather_v];
            [enc setBuffer:tmp_a offset:0 atIndex:0];
            [enc setBuffer:out_a offset:0 atIndex:1];
            [enc setBytes:&fp length:sizeof(fp) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

            if (out_rgba) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:eng->pso_apply_comp];
                [enc setBuffer:out_a offset:0 atIndex:0];
                [enc setBuffer:sbuf offset:0 atIndex:1];
                [enc setBuffer:bbuf offset:0 atIndex:2];
                [enc setBuffer:out_r offset:0 atIndex:3];
                [enc setBytes:&cmp length:sizeof(cmp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(src_w, src_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -5;
        if (out_gpu_ms) {
            *out_gpu_ms = (float)(([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
        }
        if (out_rgba) memcpy(out_rgba, [out_r contents], rgba_bytes);
        if (out_alpha) memcpy(out_alpha, [out_a contents], pix_count);
        return 0;
    }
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
