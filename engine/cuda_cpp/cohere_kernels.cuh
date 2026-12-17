/*
 * cohere_kernels.cuh - Single-clip and Batched CUDA Kernels for Cohere Transcribe 2.0 Cuckoo (2.15B & Nano)
 * =========================================================================================================
 * Highlights:
 *   - Warp-level FWHT-64 Planar-32, Q4_LUT16_G64 / Q8_0_G64 dequant & single/batched row-independent GEMV
 *   - Precomputed RoPE cos/sin lookup tables (zero powf/sinf/cosf in attention inner loops)
 *   - 3-point variable-length right-edge masking for 0.00% batch-vs-single parity:
 *       1) Subsampler Conv2d (oh < T_out[b], 0 <= ih < T_in[b], zero pad write)
 *       2) Conformer dw9 (t < T3[b], 0 <= ti < T3[b], zero pad write so SiLU(bias) never bleeds)
 *       3) Encoder SDPA & Decoder Cross-Attn (kt < T3[b], zero -inf NaN hazard)
 *   - Active-slot compacted Batched GQA Decoder (8 Q heads, 4 KV heads, coherent L1/L2 KV loads)
 */
#pragma once

#include "cohere_arch.hpp"

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace cuckoo_cohere {

__constant__ float c_lut16[16];

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void fwht64_to_planar32_warp(float a, float b, float &out_lo, float &out_hi) {
    const int lane = threadIdx.x & 31;
    float s = a + b;
    float d = a - b;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float os = __shfl_xor_sync(0xFFFFFFFFu, s, mask);
        float od = __shfl_xor_sync(0xFFFFFFFFu, d, mask);
        bool hi = (lane & mask) != 0;
        s = hi ? (os - s) : (s + os);
        d = hi ? (od - d) : (d + od);
    }
    out_lo = s * 0.125f;
    out_hi = d * 0.125f;
}

// =================================================================================================
// Quantization, Dequantization, Single & Strict Batched GEMV
// =================================================================================================

__global__ void permute_i8_planar32_kernel(int8_t *buf, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = g * 64;
    const int8_t e = buf[base + lane * 2];
    const int8_t o = buf[base + lane * 2 + 1];
    __syncwarp();
    buf[base + lane] = e;
    buf[base + 32 + lane] = o;
}

__global__ void u4_planar32_dequant_kernel(const uint8_t *__restrict__ u4, const half *__restrict__ sc, half *__restrict__ out, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float lut_v = c_lut16[lane & 15];
    const uint8_t b = __ldg(&u4[g * 32 + lane]);
    const float s = __half2float(__ldg(&sc[g]));
    const float lo = __shfl_sync(0xFFFFFFFFu, lut_v, b & 0x0F) * s;
    const float hi = __shfl_sync(0xFFFFFFFFu, lut_v, b >> 4) * s;
    const int64_t base = g * 64;
    out[base + lane] = __float2half(lo);
    out[base + 32 + lane] = __float2half(hi);
}

__global__ void i8_planar32_dequant_kernel(const int8_t *__restrict__ i8, const half *__restrict__ sc, half *__restrict__ out, int64_t n_groups) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float s = __half2float(__ldg(&sc[g])) * (1.0f / 127.0f);
    const int64_t base = g * 64;
    out[base + lane] = __float2half(float(__ldg(&i8[base + lane])) * s);
    out[base + 32 + lane] = __float2half(float(__ldg(&i8[base + 32 + lane])) * s);
}

// Single-row (M=1) & Strict Row-Independent Batched GEMV (`grid = ((R+7)/8, M)`, `block = 256`)
// Bit-for-bit identical accumulation for every batch row m independent of M!
template <bool OUT_F32>
__global__ void gemv_u4_planar32_batch_kernel(
    const half *__restrict__ x_rot,   // [M, C]
    const uint8_t *__restrict__ w_u4, // [R, C/2]
    const half *__restrict__ sc,      // [R, C/64]
    const float *__restrict__ bias,   // [R] or nullptr
    void *__restrict__ y_out,         // [M, R]
    int M,
    int R,
    int C
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    extern __shared__ half sx[];
    const half *x_m = x_rot + int64_t(m) * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sx[i] = x_m[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= R) return;

    const int n_groups = C >> 6;
    const uint8_t *w_row = w_u4 + int64_t(row) * (C >> 1);
    const half *sc_row = sc + int64_t(row) * n_groups;
    const float lut_v = c_lut16[lane & 15];

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        uint8_t b = __ldg(&w_row[g * 32 + lane]);
        float s = __half2float(__ldg(&sc_row[g]));
        float wl = __shfl_sync(0xFFFFFFFFu, lut_v, b & 0x0F);
        float wh = __shfl_sync(0xFFFFFFFFu, lut_v, b >> 4);
        float xl = __half2float(sx[g * 64 + lane]);
        float xh = __half2float(sx[g * 64 + 32 + lane]);
        acc += (wl * xl + wh * xh) * s;
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (bias) acc += __ldg(&bias[row]);
        const int64_t out_idx = int64_t(m) * R + row;
        if constexpr (OUT_F32) static_cast<float *>(y_out)[out_idx] = acc;
        else static_cast<half *>(y_out)[out_idx] = __float2half(acc);
    }
}

template <bool OUT_F32>
__global__ void gemv_i8_planar32_batch_kernel(
    const half *__restrict__ x_rot,   // [M, C]
    const int8_t *__restrict__ w_i8,  // [R, C]
    const half *__restrict__ sc,      // [R, C/64]
    const float *__restrict__ bias,   // [R] or nullptr
    void *__restrict__ y_out,         // [M, R]
    int M,
    int R,
    int C
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    extern __shared__ half sx[];
    const half *x_m = x_rot + int64_t(m) * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sx[i] = x_m[i];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= R) return;

    const int n_groups = C >> 6;
    const int8_t *w_row = w_i8 + int64_t(row) * C;
    const half *sc_row = sc + int64_t(row) * n_groups;

    float acc = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        float s = __half2float(__ldg(&sc_row[g])) * (1.0f / 127.0f);
        float wl = float(__ldg(&w_row[g * 64 + lane]));
        float wh = float(__ldg(&w_row[g * 64 + 32 + lane]));
        float xl = __half2float(sx[g * 64 + lane]);
        float xh = __half2float(sx[g * 64 + 32 + lane]);
        acc += (wl * xl + wh * xh) * s;
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        if (bias) acc += __ldg(&bias[row]);
        const int64_t out_idx = int64_t(m) * R + row;
        if constexpr (OUT_F32) static_cast<float *>(y_out)[out_idx] = acc;
        else static_cast<half *>(y_out)[out_idx] = __float2half(acc);
    }
}

__global__ void gemv_fp16_f32_batch_kernel(
    const half *__restrict__ x,   // [M, C]
    const half *__restrict__ w,   // [R, C]
    float *__restrict__ y_out,    // [M, R]
    int M,
    int R,
    int C
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    extern __shared__ half sx[];
    const half *x_m = x + int64_t(m) * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) sx[i] = x_m[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= R) return;
    const half *w_row = w + int64_t(row) * C;
    float acc = 0.0f;
    for (int c = lane; c < C; c += 32) {
        acc += __half2float(__ldg(&w_row[c])) * __half2float(sx[c]);
    }
    acc = warp_sum32(acc);
    if (lane == 0) y_out[int64_t(m) * R + row] = acc;
}

// =================================================================================================
// Elementwise, Norms, FWHT-64, SwiGLU
// =================================================================================================

__global__ void add_bias_f16_kernel(half *__restrict__ y, const float *__restrict__ bias, int M, int R) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(M) * R) return;
    y[idx] = __float2half(__half2float(y[idx]) + __ldg(&bias[int(idx % R)]));
}

__global__ void add_scaled_res_f16_kernel(half *__restrict__ x, const half *__restrict__ res, float scale, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = __float2half(__half2float(x[i]) + scale * __half2float(res[i]));
}

__global__ void fwht64_f16_kernel(const half *__restrict__ x, half *__restrict__ y_rot, int M, int D) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t n_groups_row = D >> 6;
    if (g >= int64_t(M) * n_groups_row) return;
    const int lane = threadIdx.x & 31;
    const int64_t base = g * 64;
    float lo, hi;
    fwht64_to_planar32_warp(__half2float(x[base + lane * 2]), __half2float(x[base + lane * 2 + 1]), lo, hi);
    y_rot[base + lane] = __float2half(lo);
    y_rot[base + 32 + lane] = __float2half(hi);
}

__global__ void rmsnorm_fwht64_kernel(
    const half *__restrict__ x,
    const float *__restrict__ w,
    half *__restrict__ y_rot,
    int D,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_groups = D >> 6;

    const half *row_x = x + int64_t(m) * D;
    half *row_y = y_rot + int64_t(m) * D;

    float sq = 0.0f;
    for (int g = warp; g < n_groups; g += n_warps) {
        int c0 = g * 64 + lane * 2;
        float v0 = __half2float(row_x[c0]);
        float v1 = __half2float(row_x[c0 + 1]);
        sq += v0 * v0 + v1 * v1;
    }
    sq = warp_sum32(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < n_warps; ++i) t += sm[i];
        sm[0] = rsqrtf(t / float(D) + eps);
    }
    __syncthreads();
    const float rstd = sm[0];
    for (int g = warp; g < n_groups; g += n_warps) {
        int c0 = g * 64 + lane * 2;
        float h0 = __half2float(row_x[c0]) * rstd * __ldg(&w[c0]);
        float h1 = __half2float(row_x[c0 + 1]) * rstd * __ldg(&w[c0 + 1]);
        float lo, hi;
        fwht64_to_planar32_warp(h0, h1, lo, hi);
        row_y[g * 64 + lane] = __float2half(lo);
        row_y[g * 64 + 32 + lane] = __float2half(hi);
    }
}

__global__ void rmsnorm_f16_batch_kernel(
    const half *__restrict__ x, // [M, D]
    const float *__restrict__ w,// [D]
    half *__restrict__ y,       // [M, D]
    int D,
    float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const half *rx = x + int64_t(m) * D;
    half *ry = y + int64_t(m) * D;
    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(rx[i]);
        sq += v * v;
    }
    sq = warp_sum32(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < n_warps; ++i) t += sm[i];
        sm[0] = rsqrtf(t / float(D) + eps);
    }
    __syncthreads();
    const float rstd = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        ry[i] = __float2half(__half2float(rx[i]) * rstd * __ldg(&w[i]));
    }
}

__global__ void swiglu_bias_fwht64_kernel(
    const half *__restrict__ gate,
    const float *__restrict__ bg,
    const half *__restrict__ up,
    const float *__restrict__ bu,
    half *__restrict__ y_rot,
    int M,
    int D
) {
    const int64_t n_groups_row = D >> 6;
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= int64_t(M) * n_groups_row) return;
    const int lane = threadIdx.x & 31;
    const int m = int(g / n_groups_row);
    const int gr = int(g - int64_t(m) * n_groups_row);
    const int c0 = gr * 64 + lane * 2;
    const int64_t base = int64_t(m) * D + c0;

    float g0 = __half2float(gate[base]) + (bg ? __ldg(&bg[c0]) : 0.0f);
    float g1 = __half2float(gate[base + 1]) + (bg ? __ldg(&bg[c0 + 1]) : 0.0f);
    float u0 = __half2float(up[base]) + (bu ? __ldg(&bu[c0]) : 0.0f);
    float u1 = __half2float(up[base + 1]) + (bu ? __ldg(&bu[c0 + 1]) : 0.0f);
    float lo, hi;
    fwht64_to_planar32_warp(silu_f(g0) * u0, silu_f(g1) * u1, lo, hi);
    y_rot[int64_t(m) * D + gr * 64 + lane] = __float2half(lo);
    y_rot[int64_t(m) * D + gr * 64 + 32 + lane] = __float2half(hi);
}

// =================================================================================================
// Streamed Right-Edge-Masked Conv2d Subsampler Kernels (cublasGemmEx for pointwise 256x256!)
// =================================================================================================

/** Batched Conv2d (in=1, out=256, k=3, s=2, pad=1) + SiLU with strict right-edge mask `oh < T_out[b]`. */
__global__ void conv2d_in1_k3s2_silu_batch_kernel(
    const half *__restrict__ x,          // [B, H_in_s, W_in]
    const int32_t *__restrict__ H_in_b,  // [B]
    const int32_t *__restrict__ H_out_b, // [B]
    const half *__restrict__ w,          // [256, 1, 3, 3]
    const float *__restrict__ b_bias,    // [256]
    half *__restrict__ y,                // [B, 256, H_out_s, W_out]
    int B, int H_in_s, int W_in, int H_out_s, int W_out
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t per_b = 256LL * H_out_s * W_out;
    if (idx >= int64_t(B) * per_b) return;
    const int b = int(idx / per_b);
    const int64_t rem = idx - int64_t(b) * per_b;
    const int ow = int(rem % W_out);
    const int64_t tmp = rem / W_out;
    const int oh = int(tmp % H_out_s);
    const int c = int(tmp / H_out_s);

    const int H_out_cur = __ldg(&H_out_b[b]);
    if (oh >= H_out_cur) {
        y[idx] = __float2half(0.0f);
        return;
    }
    const int H_in_cur = __ldg(&H_in_b[b]);
    const half *xb = x + int64_t(b) * H_in_s * W_in;
    const half *wc = w + c * 9;
    float acc = __ldg(&b_bias[c]);
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= H_in_cur) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw < 0 || iw >= W_in) continue;
            acc += __half2float(__ldg(&xb[int64_t(ih) * W_in + iw])) * __half2float(__ldg(&wc[kh * 3 + kw]));
        }
    }
    y[idx] = __float2half(silu_f(acc));
}

/** Batched Depthwise Conv2d (C=256, k=3, s=2, pad=1) with strict right-edge mask `oh < H_out_b[b]`. */
__global__ void conv2d_dw256_k3s2_batch_kernel(
    const half *__restrict__ x,          // [B, 256, H_in_s, W_in]
    const int32_t *__restrict__ H_in_b,  // [B]
    const int32_t *__restrict__ H_out_b, // [B]
    const half *__restrict__ w,          // [256, 1, 3, 3]
    const float *__restrict__ b_bias,    // [256]
    half *__restrict__ y,                // [B, 256, H_out_s, W_out]
    int B, int H_in_s, int W_in, int H_out_s, int W_out
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t per_b = 256LL * H_out_s * W_out;
    if (idx >= int64_t(B) * per_b) return;
    const int b = int(idx / per_b);
    const int64_t rem = idx - int64_t(b) * per_b;
    const int ow = int(rem % W_out);
    const int64_t tmp = rem / W_out;
    const int oh = int(tmp % H_out_s);
    const int c = int(tmp / H_out_s);

    const int H_out_cur = __ldg(&H_out_b[b]);
    if (oh >= H_out_cur) {
        y[idx] = __float2half(0.0f);
        return;
    }
    const int H_in_cur = __ldg(&H_in_b[b]);
    const half *xc = x + (int64_t(b) * 256LL + c) * H_in_s * W_in;
    const half *wc = w + c * 9;
    float acc = __ldg(&b_bias[c]);
    #pragma unroll
    for (int kh = 0; kh < 3; ++kh) {
        int ih = oh * 2 + kh - 1;
        if (ih < 0 || ih >= H_in_cur) continue;
        #pragma unroll
        for (int kw = 0; kw < 3; ++kw) {
            int iw = ow * 2 + kw - 1;
            if (iw < 0 || iw >= W_in) continue;
            acc += __half2float(__ldg(&xc[int64_t(ih) * W_in + iw])) * __half2float(__ldg(&wc[kh * 3 + kw]));
        }
    }
    y[idx] = __float2half(acc);
}

/** Bias + SiLU + strict right-edge zeroing after TensorCore `cublasGemmStridedBatchedEx` pointwise 256x256. */
__global__ void conv2d_pw256_bias_silu_masked_batch_kernel(
    half *__restrict__ y,               // [B, 256, H_s, W]
    const float *__restrict__ b_bias,   // [256]
    const int32_t *__restrict__ H_cur_b,// [B]
    int B, int H_s, int W
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t per_b = 256LL * H_s * W;
    if (idx >= int64_t(B) * per_b) return;
    const int b = int(idx / per_b);
    const int64_t rem = idx - int64_t(b) * per_b;
    const int64_t tmp = rem / W;
    const int oh = int(tmp % H_s);
    const int co = int(tmp / H_s);
    if (oh >= __ldg(&H_cur_b[b])) {
        y[idx] = __float2half(0.0f);
        return;
    }
    float v = __half2float(y[idx]) + __ldg(&b_bias[co]);
    y[idx] = __float2half(silu_f(v));
}

/** Reorder [b_sub, 256, T3_s, 16] -> dest [slot_off + b, T3_dst_s, 4096] + Planar-32 FWHT-64, zeroing pad t >= T3_b[b]. */
__global__ void sub_nchw_to_tcf_fwht64_batch_kernel(
    const half *__restrict__ x_nchw,   // [b_sub, 256, T3_src_s, 16]
    const int32_t *__restrict__ T3_b,  // [b_sub]
    half *__restrict__ y_rot,          // [B_enc, T3_dst_s, 4096]
    int slot_off,
    int b_sub,
    int T3_src_s,
    int T3_dst_s
) {
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t per_b_grp = int64_t(T3_dst_s) * 64LL;
    if (g >= int64_t(b_sub) * per_b_grp) return;
    const int lane = threadIdx.x & 31;
    const int b = int(g / per_b_grp);
    const int64_t rem = g - int64_t(b) * per_b_grp;
    const int t = int(rem >> 6);
    const int gr = int(rem & 63);
    const int64_t dst_row = (int64_t(slot_off + b) * T3_dst_s + t) * 4096LL;

    if (t >= __ldg(&T3_b[b])) {
        y_rot[dst_row + gr * 64 + lane] = __float2half(0.0f);
        y_rot[dst_row + gr * 64 + 32 + lane] = __float2half(0.0f);
        return;
    }
    const int col0 = gr * 64 + lane * 2;
    const int c0 = col0 >> 4, f0 = col0 & 15;
    const int c1 = (col0 + 1) >> 4, f1 = (col0 + 1) & 15;
    const half *xb = x_nchw + int64_t(b) * 256LL * T3_src_s * 16LL;
    float a = __half2float(__ldg(&xb[(int64_t(c0) * T3_src_s + t) * 16 + f0]));
    float b_val = __half2float(__ldg(&xb[(int64_t(c1) * T3_src_s + t) * 16 + f1]));
    float lo, hi;
    fwht64_to_planar32_warp(a, b_val, lo, hi);
    y_rot[dst_row + gr * 64 + lane] = __float2half(lo);
    y_rot[dst_row + gr * 64 + 32 + lane] = __float2half(hi);
}

// =================================================================================================
// Masked Batched Conformer Encoder Kernels (Precomputed RoPE + Strict T3[b] Bounds)
// =================================================================================================

/** Batched Encoder QK RMSNorm + Precomputed Half-Split RoPE + Transpose `[B, T3_s, 8*HD] -> [B, 8, T3_s, HD]`. */
template <int HD>
__global__ void enc_qkv_prep_batch_kernel(
    const half *__restrict__ q_in,       // [B, T3_s, 8*HD]
    const half *__restrict__ k_in,       // [B, T3_s, 8*HD]
    const half *__restrict__ v_in,       // [B, T3_s, 8*HD]
    const float *__restrict__ qnw,       // [HD]
    const float *__restrict__ knw,       // [HD]
    const float *__restrict__ rope_cos,  // [kMaxEncFrames, HD/2]
    const float *__restrict__ rope_sin,  // [kMaxEncFrames, HD/2]
    const int32_t *__restrict__ T3_b,    // [B]
    half *__restrict__ q_out,            // [B, 8, T3_s, HD]
    half *__restrict__ k_out,            // [B, 8, T3_s, HD]
    half *__restrict__ v_out,            // [B, 8, T3_s, HD]
    int B,
    int T3_s,
    float eps
) {
    static_assert(HD % 32 == 0 && (HD % 2) == 0, "HD must be a multiple of 32");
    constexpr int ELEMS = HD / 32;
    constexpr int HALF = HD / 2;
    constexpr int PAIRS = (HALF + 31) / 32;
    constexpr int ENC_H = 8 * HD;

    const int64_t wid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (wid >= int64_t(B) * T3_s * 8LL) return;
    const int lane = threadIdx.x & 31;
    const int h = int(wid & 7);
    const int64_t bt = wid >> 3;
    const int t = int(bt % T3_s);
    const int b = int(bt / T3_s);

    const int64_t out_base = ((int64_t(b) * 8LL + h) * T3_s + t) * HD;
    if (t >= __ldg(&T3_b[b])) {
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            int d = lane + i * 32;
            q_out[out_base + d] = __float2half(0.0f);
            k_out[out_base + d] = __float2half(0.0f);
            v_out[out_base + d] = __float2half(0.0f);
        }
        return;
    }

    const int64_t in_base = (int64_t(b) * T3_s + t) * ENC_H + h * HD;
    float qsq = 0.0f, ksq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        int d = lane + i * 32;
        float qv_i = __half2float(q_in[in_base + d]);
        float kv_i = __half2float(k_in[in_base + d]);
        qsq += qv_i * qv_i;
        ksq += kv_i * kv_i;
        v_out[out_base + d] = v_in[in_base + d];
    }
    float qr = rsqrtf(warp_sum32(qsq) / float(HD) + eps);
    float kr = rsqrtf(warp_sum32(ksq) / float(HD) + eps);

    const float *rc = rope_cos + int64_t(t) * HALF;
    const float *rs = rope_sin + int64_t(t) * HALF;

    #pragma unroll
    for (int p = 0; p < PAIRS; ++p) {
        int j = lane + p * 32;
        if (j < HALF) {
            float cs = __ldg(&rc[j]);
            float sn = __ldg(&rs[j]);

            float q0 = __half2float(q_in[in_base + j]) * qr * __ldg(&qnw[j]);
            float q1 = __half2float(q_in[in_base + j + HALF]) * qr * __ldg(&qnw[j + HALF]);
            q_out[out_base + j] = __float2half(q0 * cs - q1 * sn);
            q_out[out_base + j + HALF] = __float2half(q1 * cs + q0 * sn);

            float k0 = __half2float(k_in[in_base + j]) * kr * __ldg(&knw[j]);
            float k1 = __half2float(k_in[in_base + j + HALF]) * kr * __ldg(&knw[j + HALF]);
            k_out[out_base + j] = __float2half(k0 * cs - k1 * sn);
            k_out[out_base + j + HALF] = __float2half(k1 * cs + k0 * sn);
        }
    }
}

/** Batched Bidirectional Encoder Online-Softmax SDPA with strict per-clip key bound `kt < T3_b[b]`. */
template <int HD>
__global__ void enc_sdpa_batch_kernel(
    const half *__restrict__ Q,       // [B, 8, T3_s, HD]
    const half *__restrict__ K,       // [B, 8, T3_s, HD]
    const half *__restrict__ V,       // [B, 8, T3_s, HD]
    const int32_t *__restrict__ T3_b, // [B]
    half *__restrict__ out,           // [B, T3_s, 8*HD]
    int B,
    int T3_s,
    float scale
) {
    constexpr int ELEMS = HD / 32;
    constexpr int ENC_H = 8 * HD;
    const int64_t wid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (wid >= int64_t(B) * 8LL * T3_s) return;
    const int lane = threadIdx.x & 31;
    const int qt = int(wid % T3_s);
    const int64_t bh = wid / T3_s;
    const int h = int(bh & 7);
    const int b = int(bh >> 3);

    const int T_cur = __ldg(&T3_b[b]);
    half *orow = out + (int64_t(b) * T3_s + qt) * ENC_H + h * HD;
    if (qt >= T_cur || T_cur <= 0) {
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) orow[lane + i * 32] = __float2half(0.0f);
        return;
    }

    const int64_t bh_off = (int64_t(b) * 8LL + h) * T3_s * HD;
    const half *qh = Q + bh_off + int64_t(qt) * HD;
    const half *kh_base = K + bh_off;
    const half *vh_base = V + bh_off;

    float qv[ELEMS], acc[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        qv[i] = __half2float(__ldg(&qh[lane + i * 32]));
        acc[i] = 0.0f;
    }
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int kt = 0; kt < T_cur; ++kt) {
        const half *kr = kh_base + int64_t(kt) * HD;
        const half *vr = vh_base + int64_t(kt) * HD;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) dot += qv[i] * __half2float(__ldg(&kr[lane + i * 32]));
        float score = warp_sum32(dot) * scale;
        float new_m = fmaxf(m_max, score);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_m);
        float p = expf(score - new_m);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) acc[i] = acc[i] * alpha + p * __half2float(__ldg(&vr[lane + i * 32]));
        m_max = new_m;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) orow[lane + i * 32] = __float2half(acc[i] * inv_l);
}

__global__ void conformer_glu_kernel(
    const half *__restrict__ pw1,  // [M, 2*D]
    const float *__restrict__ b,   // [2*D]
    half *__restrict__ glu_out,    // [M, D]
    int M,
    int D
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(M) * D) return;
    const int t = int(idx / D);
    const int c = int(idx - int64_t(t) * D);
    const int64_t row = int64_t(t) * (2 * D);
    float a = __half2float(pw1[row + c]) + __ldg(&b[c]);
    float g = __half2float(pw1[row + D + c]) + __ldg(&b[D + c]);
    glu_out[idx] = __float2half(a / (1.0f + expf(-g)));
}

/**
 * Batched Conformer Depthwise Conv1d (K=9, pad=4) + bias + SiLU + Planar-32 FWHT-64.
 * Strictly masks `t < T3_b[b]` and `0 <= ti < T3_b[b]`, zeroing pad rows so `SiLU(bias)` never bleeds!
 */
__global__ void conformer_dw9_silu_fwht64_batch_kernel(
    const half *__restrict__ x,        // [B, T3_s, D]
    const int32_t *__restrict__ T3_b,  // [B]
    const half *__restrict__ dw_w,     // [D, 9]
    const float *__restrict__ dw_b,    // [D]
    half *__restrict__ y_rot,          // [B, T3_s, D]
    int B,
    int T3_s,
    int D
) {
    const int n_groups_row = D >> 6;
    const int64_t g = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= int64_t(B) * T3_s * n_groups_row) return;
    const int lane = threadIdx.x & 31;
    const int gr = int(g % n_groups_row);
    const int64_t bt = g / n_groups_row;
    const int t = int(bt % T3_s);
    const int b = int(bt / T3_s);

    const int64_t out_row = (int64_t(b) * T3_s + t) * D;
    const int T_cur = __ldg(&T3_b[b]);
    if (t >= T_cur) {
        y_rot[out_row + gr * 64 + lane] = __float2half(0.0f);
        y_rot[out_row + gr * 64 + 32 + lane] = __float2half(0.0f);
        return;
    }

    const int c0 = gr * 64 + lane * 2;
    const int c1 = c0 + 1;
    const half *xb = x + int64_t(b) * T3_s * D;

    float a0 = __ldg(&dw_b[c0]);
    float a1 = __ldg(&dw_b[c1]);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        int ti = t + k - 4;
        if (ti >= 0 && ti < T_cur) {
            a0 += __half2float(__ldg(&xb[int64_t(ti) * D + c0])) * __half2float(__ldg(&dw_w[c0 * 9 + k]));
            a1 += __half2float(__ldg(&xb[int64_t(ti) * D + c1])) * __half2float(__ldg(&dw_w[c1 * 9 + k]));
        }
    }
    float lo, hi;
    fwht64_to_planar32_warp(silu_f(a0), silu_f(a1), lo, hi);
    y_rot[out_row + gr * 64 + lane] = __float2half(lo);
    y_rot[out_row + gr * 64 + 32 + lane] = __float2half(hi);
}

/** Scatter batched Cross-KV `[bc, T3_blk, 1024]` into `[B_dec, 8, T3_cap, 128]` starting at `slot_off`. */
__global__ void dec_cross_kv_prep_batch_kernel(
    const half *__restrict__ k_in,    // [bc, T3_blk, 1024]
    const half *__restrict__ v_in,    // [bc, T3_blk, 1024]
    const float *__restrict__ knw,    // [128]
    const int32_t *__restrict__ T3_b, // [bc]
    half *__restrict__ ck_layer,      // [B_dec, 8, T3_cap, 128]
    half *__restrict__ cv_layer,      // [B_dec, 8, T3_cap, 128]
    int slot_off,
    int bc,
    int T3_blk,
    int T3_cap,
    float eps
) {
    const int64_t wid = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (wid >= int64_t(bc) * T3_blk * 8LL) return;
    const int lane = threadIdx.x & 31;
    const int h = int(wid & 7);
    const int64_t bt = wid >> 3;
    const int t = int(bt % T3_blk);
    const int b = int(bt / T3_blk);
    if (t >= __ldg(&T3_b[b])) return;

    const int64_t ib = (int64_t(b) * T3_blk + t) * kDecHidden + h * kDecHeadDim;
    const int64_t ob = ((int64_t(slot_off + b) * kDecHeads + h) * T3_cap + t) * kDecHeadDim;

    float kv[4];
    float ksq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        kv[i] = __half2float(k_in[ib + d]);
        ksq += kv[i] * kv[i];
        cv_layer[ob + d] = v_in[ib + d];
    }
    float rstd = rsqrtf(warp_sum32(ksq) / float(kDecHeadDim) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        ck_layer[ob + d] = __float2half(kv[i] * rstd * __ldg(&knw[d]));
    }
}

// =================================================================================================
// Active-Slot Compacted Batched GQA Decoder Kernels
// =================================================================================================

/** Batched Quantized Token Embedding lookup + inverse FWHT-64 (`grid = dim3((D/64 + 7)/8, B_act)`, `block = 256`). */
__global__ void embed_lookup_q_batch_kernel(
    const void *__restrict__ w_ptr,
    const half *__restrict__ sc_ptr,
    const int32_t *__restrict__ tok_ids, // [B_act]
    half *__restrict__ out_x,            // [B_act, D]
    int B_act,
    int D,
    int vocab_size,
    bool is_i8
) {
    const int m = blockIdx.y;
    if (m >= B_act) return;
    const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int n_groups = D >> 6;
    if (g >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const int tok_id = __ldg(&tok_ids[m]);
    half *out_m = out_x + int64_t(m) * D;
    if (tok_id < 0 || tok_id >= vocab_size) {
        out_m[g * 64 + lane * 2] = __float2half(0.0f);
        out_m[g * 64 + lane * 2 + 1] = __float2half(0.0f);
        return;
    }
    const float sc = __half2float(__ldg(&sc_ptr[int64_t(tok_id) * n_groups + g]));
    float lo, hi;
    if (is_i8) {
        const int8_t *row = static_cast<const int8_t *>(w_ptr) + int64_t(tok_id) * D;
        const float s = sc * (1.0f / 127.0f);
        lo = float(__ldg(&row[g * 64 + lane])) * s;
        hi = float(__ldg(&row[g * 64 + 32 + lane])) * s;
    } else {
        const uint8_t *row = static_cast<const uint8_t *>(w_ptr) + int64_t(tok_id) * (D >> 1);
        const float lut_v = c_lut16[lane & 15];
        uint8_t b = __ldg(&row[g * 32 + lane]);
        lo = __shfl_sync(0xFFFFFFFFu, lut_v, b & 0x0F) * sc;
        hi = __shfl_sync(0xFFFFFFFFu, lut_v, b >> 4) * sc;
    }
    float e, o;
    fwht64_to_planar32_warp(lo, hi, e, o);
    out_m[g * 64 + lane * 2] = __float2half(e);
    out_m[g * 64 + lane * 2 + 1] = __float2half(o);
}

__global__ void embed_lookup_fp16_batch_kernel(
    const half *__restrict__ emb,
    const int32_t *__restrict__ tok_ids, // [B_act]
    half *__restrict__ out_x,            // [B_act, D]
    int B_act,
    int D,
    int vocab_size
) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(B_act) * D) return;
    const int m = int(idx / D);
    const int d = int(idx - int64_t(m) * D);
    const int tok_id = __ldg(&tok_ids[m]);
    out_x[idx] = (tok_id >= 0 && tok_id < vocab_size) ? __ldg(&emb[int64_t(tok_id) * D + d]) : __float2half(0.0f);
}

/**
 * Active-slot compacted Batched Decoder GQA Self-Attention (`grid = B_act`, `block = 256` = 8 warps).
 * Uses precomputed decoder RoPE tables and coherent L1/L2 KV cache loads.
 */
__global__ void dec_sa_gqa_batch_kernel(
    const half *__restrict__ q_in,            // [B_act, 1024]
    const half *__restrict__ k_in,            // [B_act, 512]
    const half *__restrict__ v_in,            // [B_act, 512]
    const float *__restrict__ qnw,            // [128]
    const float *__restrict__ knw,            // [128]
    const float *__restrict__ dec_rope_cos,   // [kMaxDecLen, 64]
    const float *__restrict__ dec_rope_sin,   // [kMaxDecLen, 64]
    half *__restrict__ sk_layer,              // [B_dec, 4, T_self_cap, 128]
    half *__restrict__ sv_layer,              // [B_dec, 4, T_self_cap, 128]
    const int32_t *__restrict__ active_slots, // [B_act]
    const int32_t *__restrict__ pos_arr,      // [B_act]
    half *__restrict__ out,                   // [B_act, 1024]
    int B_act,
    int T_self_cap,
    float eps
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const int slot = __ldg(&active_slots[m]);
    const int pos = __ldg(&pos_arr[m]);
    if (pos < 0 || pos >= T_self_cap) return;

    const int h = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    const float *rc = dec_rope_cos + int64_t(pos) * 64;
    const float *rs = dec_rope_sin + int64_t(pos) * 64;
    half *sk_slot = sk_layer + int64_t(slot) * kDecKvHeads * T_self_cap * kDecHeadDim;
    half *sv_slot = sv_layer + int64_t(slot) * kDecKvHeads * T_self_cap * kDecHeadDim;

    // 1. Warps 0..3: RMSNorm + precomputed half-split RoPE on K[h], write K & V to slot cache[h, pos]
    if (h < kDecKvHeads) {
        const half *ki = k_in + int64_t(m) * (kDecKvHeads * kDecHeadDim) + h * kDecHeadDim;
        const half *vi = v_in + int64_t(m) * (kDecKvHeads * kDecHeadDim) + h * kDecHeadDim;
        float ksq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = __half2float(ki[lane + i * 32]);
            ksq += v * v;
        }
        float kr = rsqrtf(warp_sum32(ksq) / float(kDecHeadDim) + eps);
        half *kc = sk_slot + (int64_t(h) * T_self_cap + pos) * kDecHeadDim;
        half *vc = sv_slot + (int64_t(h) * T_self_cap + pos) * kDecHeadDim;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int j = lane + p * 32;
            float cs = __ldg(&rc[j]);
            float sn = __ldg(&rs[j]);
            float k0 = __half2float(ki[j]) * kr * __ldg(&knw[j]);
            float k1 = __half2float(ki[j + 64]) * kr * __ldg(&knw[j + 64]);
            kc[j] = __float2half(k0 * cs - k1 * sn);
            kc[j + 64] = __float2half(k1 * cs + k0 * sn);
            vc[j] = vi[j];
            vc[j + 64] = vi[j + 64];
        }
    }
    __syncthreads();

    // 2. All 8 warps: RMSNorm + precomputed half-split RoPE on Q[h]
    const half *qi = q_in + int64_t(m) * kDecHidden + h * kDecHeadDim;
    float qsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = __half2float(qi[lane + i * 32]);
        qsq += v * v;
    }
    float qr = rsqrtf(warp_sum32(qsq) / float(kDecHeadDim) + eps);
    float qv[4];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int j = lane + p * 32;
        float cs = __ldg(&rc[j]);
        float sn = __ldg(&rs[j]);
        float q0 = __half2float(qi[j]) * qr * __ldg(&qnw[j]);
        float q1 = __half2float(qi[j + 64]) * qr * __ldg(&qnw[j + 64]);
        qv[p] = q0 * cs - q1 * sn;
        qv[p + 2] = q1 * cs + q0 * sn;
    }

    // 3. Causal GQA SDPA over 0..pos (kv_h = h >> 1)
    const int kv_h = h >> 1;
    const half *kbase = sk_slot + int64_t(kv_h) * T_self_cap * kDecHeadDim;
    const half *vbase = sv_slot + int64_t(kv_h) * T_self_cap * kDecHeadDim;
    const float scale = 1.0f / sqrtf(float(kDecHeadDim));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int t = 0; t <= pos; ++t) {
        const half *kr = kbase + int64_t(t) * kDecHeadDim;
        const half *vr = vbase + int64_t(t) * kDecHeadDim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * __half2float(kr[lane + i * 32]);
        float sc = warp_sum32(dot) * scale;
        float nm = fmaxf(m_max, sc);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - nm);
        float p = expf(sc - nm);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __half2float(vr[lane + i * 32]);
        m_max = nm;
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    half *out_m = out + int64_t(m) * kDecHidden + h * kDecHeadDim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) out_m[lane + i * 32] = __float2half(acc[i] * inv_l);
}

/** Active-slot compacted Batched Decoder Cross-Attention (`grid = B_act`, `block = 256` = 8 warps, `t < T3_slot[slot]`). */
__global__ void dec_ca_batch_kernel(
    const half *__restrict__ q_in,            // [B_act, 1024]
    const float *__restrict__ qnw,            // [128]
    const half *__restrict__ ck_layer,        // [B_dec, 8, T3_cap, 128]
    const half *__restrict__ cv_layer,        // [B_dec, 8, T3_cap, 128]
    const int32_t *__restrict__ active_slots, // [B_act]
    const int32_t *__restrict__ t3_slot,      // [B_dec]
    half *__restrict__ out,                   // [B_act, 1024]
    int B_act,
    int T3_cap,
    float eps
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const int slot = __ldg(&active_slots[m]);
    const int T3 = min(T3_cap, max(0, __ldg(&t3_slot[slot])));

    const int h = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const half *qi = q_in + int64_t(m) * kDecHidden + h * kDecHeadDim;
    float qv[4];
    float qsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        qv[i] = __half2float(qi[lane + i * 32]);
        qsq += qv[i] * qv[i];
    }
    float qr = rsqrtf(warp_sum32(qsq) / float(kDecHeadDim) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] *= qr * __ldg(&qnw[lane + i * 32]);

    const int64_t sh_off = (int64_t(slot) * kDecHeads + h) * T3_cap * kDecHeadDim;
    const half *kbase = ck_layer + sh_off;
    const half *vbase = cv_layer + sh_off;
    const float scale = 1.0f / sqrtf(float(kDecHeadDim));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -FLT_MAX, l_sum = 0.0f;
    for (int t = 0; t < T3; ++t) {
        const half *kr = kbase + int64_t(t) * kDecHeadDim;
        const half *vr = vbase + int64_t(t) * kDecHeadDim;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qv[i] * __half2float(kr[lane + i * 32]);
        float sc = warp_sum32(dot) * scale;
        float nm = fmaxf(m_max, sc);
        float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - nm);
        float p = expf(sc - nm);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * alpha + p * __half2float(vr[lane + i * 32]);
        m_max = nm;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    half *out_m = out + int64_t(m) * kDecHidden + h * kDecHeadDim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) out_m[lane + i * 32] = __float2half(acc[i] * inv_l);
}

/** NaN-immune, smallest-index tie-break batched Argmax (`grid = B_act`, `block = 256`). */
__global__ void argmax_f32_batch_kernel(
    const float *__restrict__ logits, // [B_act, V]
    int32_t *__restrict__ out_ids,    // [B_act]
    int B_act,
    int V
) {
    const int m = blockIdx.x;
    if (m >= B_act) return;
    const float *row = logits + int64_t(m) * V;
    __shared__ float sm_v[256];
    __shared__ int sm_i[256];
    float bv = -INFINITY;
    int bi = -1;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __ldg(&row[i]);
        if (isfinite(v) && (bi < 0 || v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    sm_v[threadIdx.x] = bv;
    sm_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            int oi = sm_i[threadIdx.x + s];
            float ov = sm_v[threadIdx.x + s];
            int ci = sm_i[threadIdx.x];
            float cv = sm_v[threadIdx.x];
            if (oi >= 0 && (ci < 0 || ov > cv || (ov == cv && oi < ci))) {
                sm_v[threadIdx.x] = ov;
                sm_i[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[m] = (sm_i[0] >= 0) ? sm_i[0] : 0;
}

} // namespace cuckoo_cohere
