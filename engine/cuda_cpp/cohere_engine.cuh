/*
 * cohere_engine.cuh - Unified Single & Dynamic Batched CUDA GPU Engine for Cohere Transcribe 2.0 (2.15B & Nano)
 * =============================================================================================================
 * Architectural highlights:
 *   - Single code path for both B=1 and B=128..1024 (zero divergence between single and batched math).
 *   - 1-ULP FP16 GPU Mel (SplitMix64 Box-Muller dither + radix-2 FFT512 + FP64 ddof=1 per-clip norm).
 *   - Streamed Conv2d subsampler (`b_sub <= 8`) + TensorCore `cublasGemmStridedBatchedEx` pointwise 256x256
 *     (< 0.6 GiB subsampler scratch even at B_enc=256 vs 17.1 GiB naive NCHW).
 *   - Strict 3-point variable-length right-edge masking (Conv2d, Conformer dw9, Enc SDPA & Dec Cross-Attn).
 *   - Dynamic VRAM-budgeted wave scheduler: scales to ENC=256 / DEC=1024 on H200 (141 GiB) and auto-clamps
 *     cleanly on L4 (24 GiB) and T4 (16 GiB).
 *   - Supports both TensorCore `cublasGemmEx` (default) and bit-exact row-independent `--strict-gemv`.
 */
#pragma once

#include "cohere_arena.hpp"
#include "cohere_kernels.cuh"
#include "cohere_mel.cuh"
#include "cohere_split.hpp"
#include "cohere_utf.hpp"
#include "cohere_vocab.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

namespace cuckoo_cohere {

struct CohereBatchItemResult {
    std::string text;
    double audio_s = 0.0;
    double enc_s = 0.0;
    double dec_s = 0.0;
    int tokens = 0;
    size_t chunks = 0;
};

class CuckooCohereCUDA {
public:
    CuckooCohereCUDA() = default;
    CuckooCohereCUDA(const CuckooCohereCUDA &) = delete;
    CuckooCohereCUDA &operator=(const CuckooCohereCUDA &) = delete;

    mutable std::mutex infer_mtx_;
    bool loaded_ = false;
    int device_id = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    GpuArena weights_arena, runtime_arena;
    CohereBatchWorkspace batch_ws;

    int n_enc = 48, n_dec = 8;
    int enc_h = 1280, enc_inter = 3840, enc_heads = 8, enc_hd = 160;
    int dec_h = 1024, dec_inter = 3072, dec_heads = 8, dec_kv_heads = 4, dec_hd = 128;
    int vocab_size = 16384;
    float eps = 2.44140625e-10f, enc_ff_scale = 0.5f, enc_theta = 10000.0f, dec_theta = 10000.0f;
    float lut16[16] = {};

    double load_s = 0.0;
    size_t weights_bytes = 0, runtime_bytes = 0, peak_alloc_bytes = 0;
    size_t max_w_elems_cap = 0;

    CohereVocab vocab;
    std::vector<float> h_mel_fb; // [128 * 257]
    std::vector<float> h_win512; // [512]

    // Weights in weights_arena
    half *d_pre_w[5] = {}; // conv 0,2,3,5,6
    float *d_pre_b[5] = {};
    GpuLinearQ pre_out;
    std::vector<GpuEncLayer> enc;
    float *d_enc_final_norm = nullptr;
    GpuLinearQ enc_bridge;
    GpuLinearQ embed_tokens;
    bool embed_is_fp16 = false;
    half *d_embed_fp16 = nullptr;
    std::vector<GpuDecLayer> dec;
    float *d_dec_final_norm = nullptr;

    // Precomputed static GPU tables & scratch in runtime_arena
    void *d_cublas_ws = nullptr;
    half *d_w_scratch = nullptr;
    float *d_win512 = nullptr;      // [512]
    float *d_fft_tw_r = nullptr;    // [512]
    float *d_fft_tw_i = nullptr;    // [512]
    float *d_mel_fb = nullptr;      // [128 * 257]
    float *d_enc_rope_cos = nullptr;// [kMaxEncFrames * (enc_hd / 2)]
    float *d_enc_rope_sin = nullptr;// [kMaxEncFrames * (enc_hd / 2)]
    float *d_dec_rope_cos = nullptr;// [kMaxDecLen * 64]
    float *d_dec_rope_sin = nullptr;// [kMaxDecLen * 64]

    ~CuckooCohereCUDA() { destroy(); }

    void destroy_unlocked() {
        loaded_ = false;
        if (device_id >= 0) cudaSetDevice(device_id);
        if (stream) cudaStreamSynchronize(stream);
        batch_ws.free_all();
        runtime_arena.free_arena();
        weights_arena.free_arena();
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        enc.clear();
        dec.clear();
        weights_bytes = 0;
        runtime_bytes = 0;
        peak_alloc_bytes = 0;
    }

    void destroy() {
        std::lock_guard<std::mutex> lk(infer_mtx_);
        destroy_unlocked();
    }

    void update_peak_vram() {
        const size_t cur = weights_bytes + runtime_bytes + batch_ws.total_capacity();
        if (cur > peak_alloc_bytes) peak_alloc_bytes = cur;
    }

    bool load(const std::string &sph_path, int dev_id, std::string &err);

    // Linear Y[M, R] = X_rot[M, C] @ W[R, C]^T (+ optional bias) via dequant + cuBLAS FP16 Tensor Core HMMA.
    // Supports tiled execution automatically if R * C exceeds max_w_elems_cap.
    template <typename OutT>
    bool lin_gemm_typed(const half *x_rot, const GpuLinearQ &lin, OutT *y_out, int M, bool add_bias, std::string &err) {
        if (M <= 0 || lin.R <= 0 || lin.C <= 0 || (lin.C & 63) != 0) {
            err = "Invalid dimensions in lin_gemm";
            return false;
        }
        const cudaDataType_t out_dt = std::is_same<OutT, float>::value ? CUDA_R_32F : CUDA_R_16F;
        const int max_rows = std::max(1, int(max_w_elems_cap / size_t(lin.C)));
        const float alpha = 1.0f, beta = 0.0f;
        const int n_grp_row = lin.C >> 6;

        for (int r0 = 0; r0 < lin.R; r0 += max_rows) {
            const int r_cur = std::min(max_rows, lin.R - r0);
            const int64_t n_groups = int64_t(r_cur) * n_grp_row;
            const int blocks = int((n_groups + 7) / 8);
            const half *sc_sub = lin.sc + int64_t(r0) * n_grp_row;
            if (lin.is_i8) {
                const int8_t *w_sub = static_cast<const int8_t *>(lin.w) + int64_t(r0) * lin.C;
                i8_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(w_sub, sc_sub, d_w_scratch, n_groups);
            } else {
                const uint8_t *w_sub = static_cast<const uint8_t *>(lin.w) + int64_t(r0) * (lin.C >> 1);
                u4_planar32_dequant_kernel<<<blocks, 256, 0, stream>>>(w_sub, sc_sub, d_w_scratch, n_groups);
            }
            CHECK_CUDA(cudaGetLastError(), err);
            CHECK_CUBLAS(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                r_cur, M, lin.C,
                &alpha,
                d_w_scratch, CUDA_R_16F, lin.C,
                x_rot, CUDA_R_16F, lin.C,
                &beta,
                y_out + r0, out_dt, lin.R,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            ), err);
        }
        if constexpr (std::is_same<OutT, half>::value) {
            if (add_bias && lin.bias) {
                const int64_t tot = int64_t(M) * lin.R;
                add_bias_f16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(y_out, lin.bias, M, lin.R);
                CHECK_CUDA(cudaGetLastError(), err);
            }
        }
        return true;
    }

    // Batched decoder linear: uses row-independent zero-unpack warp GEMV when `strict_gemv || M == 1`,
    // and cuBLAS TensorCore HMMA otherwise for peak H200/L4 throughput!
    template <typename OutT>
    bool lin_dec_batch(const half *x_rot, const GpuLinearQ &lin, OutT *y_out, int M, bool strict_gemv, std::string &err) {
        if (strict_gemv || M == 1) {
            constexpr bool kOutF32 = std::is_same<OutT, float>::value;
            const dim3 grid((lin.R + 7) / 8, M);
            const size_t smem = size_t(lin.C) * sizeof(half);
            if (lin.is_i8) {
                gemv_i8_planar32_batch_kernel<kOutF32><<<grid, 256, smem, stream>>>(
                    x_rot, static_cast<const int8_t *>(lin.w), lin.sc, lin.bias, y_out, M, lin.R, lin.C);
            } else {
                gemv_u4_planar32_batch_kernel<kOutF32><<<grid, 256, smem, stream>>>(
                    x_rot, static_cast<const uint8_t *>(lin.w), lin.sc, lin.bias, y_out, M, lin.R, lin.C);
            }
            CHECK_CUDA(cudaGetLastError(), err);
            return true;
        }
        return lin_gemm_typed<OutT>(x_rot, lin, y_out, M, lin.bias != nullptr, err);
    }

    bool layout_batch_workspace(
        int B_dec,
        int B_enc,
        int b_sub,
        int T_mel_cap,
        int T1_cap,
        int T2_cap,
        int T3_cap,
        int T_self_cap,
        size_t tot_wav_elems,
        size_t tot_frames,
        std::string &err
    ) {
        const size_t cross_kv_elems = size_t(n_dec) * size_t(B_dec) * size_t(dec_heads) * size_t(T3_cap) * size_t(dec_hd);
        const size_t self_kv_elems = size_t(n_dec) * size_t(B_dec) * size_t(dec_kv_heads) * size_t(T_self_cap) * size_t(dec_hd);

        auto do_kv = [&]() {
            batch_ws.d_cross_k = batch_ws.kv_arena.reserve<half>(cross_kv_elems);
            batch_ws.d_cross_v = batch_ws.kv_arena.reserve<half>(cross_kv_elems);
            batch_ws.d_t3_slot = batch_ws.kv_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_self_k = batch_ws.kv_arena.reserve<half>(self_kv_elems);
            batch_ws.d_self_v = batch_ws.kv_arena.reserve<half>(self_kv_elems);
        };
        batch_ws.kv_arena.begin_count();
        do_kv();
        if (!batch_ws.kv_arena.ensure_capacity(err)) return false;
        batch_ws.kv_arena.reset_assign();
        do_kv();

        const size_t enc_rot_dim = std::max<size_t>(size_t(kSubOutDim), size_t(enc_inter));
        const size_t enc_ab_dim = std::max<size_t>(size_t(enc_inter), size_t(2 * enc_h));
        const size_t dec_rot_dim = std::max<size_t>(size_t(dec_inter), size_t(dec_h));
        const size_t sub_a_elems = size_t(b_sub) * size_t(kSubChannels) * size_t(T1_cap) * 64ULL;
        const size_t sub_b_elems = size_t(b_sub) * size_t(kSubChannels) * size_t(T2_cap) * 32ULL;

        auto do_scratch = [&]() {
            batch_ws.d_wav_raw = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_wav_elems));
            batch_ws.d_wav_dith = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_wav_elems));
            batch_ws.d_wav_off = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_wav_raw_len = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_wav_pad_len = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_frame_clip = batch_ws.scratch_arena.reserve<int32_t>(std::max<size_t>(1, tot_frames));
            batch_ws.d_frame_local_t = batch_ws.scratch_arena.reserve<int32_t>(std::max<size_t>(1, tot_frames));
            batch_ws.d_mel_frame_off = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_mel_nframes = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_pwr_f32 = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_frames) * size_t(kFftBins));
            batch_ws.d_mel_f32 = batch_ws.scratch_arena.reserve<float>(std::max<size_t>(1, tot_frames) * size_t(kMelBins));
            batch_ws.d_mel_f16 = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T_mel_cap) * size_t(kMelBins));

            batch_ws.d_sub_t0 = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_sub_t1 = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_sub_t2 = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_sub_t3 = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_sub_a = batch_ws.scratch_arena.reserve<half>(std::max<size_t>(1, sub_a_elems));
            batch_ws.d_sub_b = batch_ws.scratch_arena.reserve<half>(std::max<size_t>(1, sub_b_elems));

            batch_ws.d_enc_t3 = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_enc));
            batch_ws.d_enc_x = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T3_cap) * size_t(enc_h));
            batch_ws.d_enc_rot = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T3_cap) * enc_rot_dim);
            batch_ws.d_enc_a = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T3_cap) * enc_ab_dim);
            batch_ws.d_enc_b = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T3_cap) * enc_ab_dim);
            batch_ws.d_enc_c = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T3_cap) * size_t(enc_h));
            batch_ws.d_enc_q = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(enc_heads) * size_t(T3_cap) * size_t(enc_hd));
            batch_ws.d_enc_k = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(enc_heads) * size_t(T3_cap) * size_t(enc_hd));
            batch_ws.d_enc_v = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(enc_heads) * size_t(T3_cap) * size_t(enc_hd));
            batch_ws.d_enc_proj = batch_ws.scratch_arena.reserve<half>(size_t(B_enc) * size_t(T3_cap) * size_t(dec_h));

            batch_ws.d_active_slots = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_tok = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_pos = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_argmax = batch_ws.scratch_arena.reserve<int32_t>(size_t(B_dec));
            batch_ws.d_dec_x = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_h));
            batch_ws.d_dec_rot = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * dec_rot_dim);
            batch_ws.d_dec_q = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_h));
            batch_ws.d_dec_k = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_kv_heads * dec_hd));
            batch_ws.d_dec_v = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_kv_heads * dec_hd));
            batch_ws.d_dec_att = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_h));
            batch_ws.d_dec_g = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_inter));
            batch_ws.d_dec_u = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_inter));
            batch_ws.d_dec_tmp = batch_ws.scratch_arena.reserve<half>(size_t(B_dec) * size_t(dec_h));
            batch_ws.d_logits = batch_ws.scratch_arena.reserve<float>(size_t(B_dec) * size_t(vocab_size));
        };
        batch_ws.scratch_arena.begin_count();
        do_scratch();
        if (!batch_ws.scratch_arena.ensure_capacity(err)) return false;
        batch_ws.scratch_arena.reset_assign();
        do_scratch();

        update_peak_vram();
        return true;
    }

    bool run_dec_step_batch(
        int B_dec,
        int B_act,
        int T3_cap,
        int T_self_cap,
        const int32_t *h_active_slots,
        const int32_t *h_tok,
        const int32_t *h_pos,
        bool need_logits,
        bool strict_gemv,
        int32_t *h_out_ids,
        std::string &err
    ) {
        StreamSyncOnExit step_sync{stream, false};
        CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_active_slots, h_active_slots, size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_tok, h_tok, size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
        CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_pos, h_pos, size_t(B_act) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

        const int64_t dec_elems = int64_t(B_act) * dec_h;
        const int dec_add_blks = int((dec_elems + 255) / 256);
        const int dec_fwht_blks = int((int64_t(B_act) * (dec_h >> 6) + 7) / 8);
        const int dec_inter_fwht_blks = int((int64_t(B_act) * (dec_inter >> 6) + 7) / 8);
        const size_t sk_layer_stride = size_t(B_dec) * size_t(dec_kv_heads) * size_t(T_self_cap) * size_t(dec_hd);
        const size_t ck_layer_stride = size_t(B_dec) * size_t(dec_heads) * size_t(T3_cap) * size_t(dec_hd);

        if (embed_is_fp16) {
            embed_lookup_fp16_batch_kernel<<<dec_add_blks, 256, 0, stream>>>(
                d_embed_fp16, batch_ws.d_tok, batch_ws.d_dec_x, B_act, dec_h, vocab_size);
        } else {
            embed_lookup_q_batch_kernel<<<dim3(((dec_h >> 6) + 7) / 8, B_act), 256, 0, stream>>>(
                embed_tokens.w, embed_tokens.sc, batch_ws.d_tok, batch_ws.d_dec_x,
                B_act, dec_h, vocab_size, embed_tokens.is_i8);
        }
        CHECK_CUDA(cudaGetLastError(), err);

        for (int li = 0; li < n_dec; ++li) {
            const auto &L = dec[size_t(li)];
            // Self-Attn GQA
            rmsnorm_fwht64_kernel<<<B_act, 256, 0, stream>>>(batch_ws.d_dec_x, L.self_norm, batch_ws.d_dec_rot, dec_h, eps);
            if (!lin_dec_batch<half>(batch_ws.d_dec_rot, L.sa_q, batch_ws.d_dec_q, B_act, strict_gemv, err) ||
                !lin_dec_batch<half>(batch_ws.d_dec_rot, L.sa_k, batch_ws.d_dec_k, B_act, strict_gemv, err) ||
                !lin_dec_batch<half>(batch_ws.d_dec_rot, L.sa_v, batch_ws.d_dec_v, B_act, strict_gemv, err)) return false;
            dec_sa_gqa_batch_kernel<<<B_act, 256, 0, stream>>>(
                batch_ws.d_dec_q, batch_ws.d_dec_k, batch_ws.d_dec_v,
                L.sa_q_norm, L.sa_k_norm, d_dec_rope_cos, d_dec_rope_sin,
                batch_ws.d_self_k + size_t(li) * sk_layer_stride,
                batch_ws.d_self_v + size_t(li) * sk_layer_stride,
                batch_ws.d_active_slots, batch_ws.d_pos, batch_ws.d_dec_att,
                B_act, T_self_cap, eps);
            fwht64_f16_kernel<<<dec_fwht_blks, 256, 0, stream>>>(batch_ws.d_dec_att, batch_ws.d_dec_rot, B_act, dec_h);
            if (!lin_dec_batch<half>(batch_ws.d_dec_rot, L.sa_o, batch_ws.d_dec_tmp, B_act, strict_gemv, err)) return false;
            add_scaled_res_f16_kernel<<<dec_add_blks, 256, 0, stream>>>(batch_ws.d_dec_x, batch_ws.d_dec_tmp, 1.0f, dec_elems);

            // Cross-Attn
            rmsnorm_fwht64_kernel<<<B_act, 256, 0, stream>>>(batch_ws.d_dec_x, L.cross_norm, batch_ws.d_dec_rot, dec_h, eps);
            if (!lin_dec_batch<half>(batch_ws.d_dec_rot, L.ca_q, batch_ws.d_dec_q, B_act, strict_gemv, err)) return false;
            dec_ca_batch_kernel<<<B_act, 256, 0, stream>>>(
                batch_ws.d_dec_q, L.ca_q_norm,
                batch_ws.d_cross_k + size_t(li) * ck_layer_stride,
                batch_ws.d_cross_v + size_t(li) * ck_layer_stride,
                batch_ws.d_active_slots, batch_ws.d_t3_slot, batch_ws.d_dec_att,
                B_act, T3_cap, eps);
            fwht64_f16_kernel<<<dec_fwht_blks, 256, 0, stream>>>(batch_ws.d_dec_att, batch_ws.d_dec_rot, B_act, dec_h);
            if (!lin_dec_batch<half>(batch_ws.d_dec_rot, L.ca_o, batch_ws.d_dec_tmp, B_act, strict_gemv, err)) return false;
            add_scaled_res_f16_kernel<<<dec_add_blks, 256, 0, stream>>>(batch_ws.d_dec_x, batch_ws.d_dec_tmp, 1.0f, dec_elems);

            // SwiGLU FFN
            rmsnorm_fwht64_kernel<<<B_act, 256, 0, stream>>>(batch_ws.d_dec_x, L.ffn_norm, batch_ws.d_dec_rot, dec_h, eps);
            if (!lin_dec_batch<half>(batch_ws.d_dec_rot, L.ffn_gate, batch_ws.d_dec_g, B_act, strict_gemv, err) ||
                !lin_dec_batch<half>(batch_ws.d_dec_rot, L.ffn_up, batch_ws.d_dec_u, B_act, strict_gemv, err)) return false;
            swiglu_bias_fwht64_kernel<<<dec_inter_fwht_blks, 256, 0, stream>>>(
                batch_ws.d_dec_g, nullptr, batch_ws.d_dec_u, nullptr, batch_ws.d_dec_rot, B_act, dec_inter);
            if (!lin_dec_batch<half>(batch_ws.d_dec_rot, L.ffn_down, batch_ws.d_dec_tmp, B_act, strict_gemv, err)) return false;
            add_scaled_res_f16_kernel<<<dec_add_blks, 256, 0, stream>>>(batch_ws.d_dec_x, batch_ws.d_dec_tmp, 1.0f, dec_elems);
            CHECK_CUDA(cudaGetLastError(), err);
        }

        if (!need_logits) {
            CHECK_CUDA(cudaStreamSynchronize(stream), err);
            step_sync.disarm = true;
            return true;
        }

        if (embed_is_fp16) {
            rmsnorm_f16_batch_kernel<<<B_act, 256, 0, stream>>>(batch_ws.d_dec_x, d_dec_final_norm, batch_ws.d_dec_rot, dec_h, eps);
            if (strict_gemv || B_act == 1) {
                gemv_fp16_f32_batch_kernel<<<dim3((vocab_size + 7) / 8, B_act), 256, size_t(dec_h) * sizeof(half), stream>>>(
                    batch_ws.d_dec_rot, d_embed_fp16, batch_ws.d_logits, B_act, vocab_size, dec_h);
            } else {
                const float alpha = 1.0f, beta = 0.0f;
                CHECK_CUBLAS(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    vocab_size, B_act, dec_h,
                    &alpha,
                    d_embed_fp16, CUDA_R_16F, dec_h,
                    batch_ws.d_dec_rot, CUDA_R_16F, dec_h,
                    &beta,
                    batch_ws.d_logits, CUDA_R_32F, vocab_size,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                ), err);
            }
        } else {
            rmsnorm_fwht64_kernel<<<B_act, 256, 0, stream>>>(batch_ws.d_dec_x, d_dec_final_norm, batch_ws.d_dec_rot, dec_h, eps);
            if (!lin_dec_batch<float>(batch_ws.d_dec_rot, embed_tokens, batch_ws.d_logits, B_act, strict_gemv, err)) return false;
        }
        argmax_f32_batch_kernel<<<B_act, 256, 0, stream>>>(batch_ws.d_logits, batch_ws.d_argmax, B_act, vocab_size);
        CHECK_CUDA(cudaGetLastError(), err);
        CHECK_CUDA(cudaMemcpyAsync(h_out_ids, batch_ws.d_argmax, size_t(B_act) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), err);
        CHECK_CUDA(cudaStreamSynchronize(stream), err);
        step_sync.disarm = true;
        return true;
    }

    bool transcribe_pcm_batch(
        const float *const *pcm_ptrs,
        const size_t *n_samples_arr,
        size_t B,
        const std::string &lang,
        const std::string &mode,
        bool pnc,
        int max_tokens,
        int enc_batch_size_arg,
        int dec_batch_size_arg,
        bool strict_gemv,
        bool anti_loop,
        std::vector<CohereBatchItemResult> &results_out,
        std::string &err
    ) {
        std::lock_guard<std::mutex> lk(infer_mtx_);
        results_out.clear();
        if (!loaded_) { err = "CuckooCohereCUDA model is not loaded"; return false; }
        CHECK_CUDA(cudaSetDevice(device_id), err);
        if (B == 0) return true;
        if (!n_samples_arr || !pcm_ptrs) { err = "Null batch array argument"; return false; }

        std::vector<int> prompt;
        try {
            prompt = vocab.build_prompt(lang, mode, pnc);
        } catch (const std::exception &ex) {
            err = ex.what();
            return false;
        }
        if (int(prompt.size()) >= kMaxDecLen - 1) {
            err = "Decoder prompt exceeds kMaxDecLen";
            return false;
        }
        const int eos_id = vocab.tokens.at("eos");
        const int clamped_tok = std::clamp(max_tokens > 0 ? max_tokens : 512, 1, kMaxDecLen - int(prompt.size()) - 1);
        const int T_self_cap = std::min(kMaxDecLen, int(prompt.size()) + clamped_tok + 1);

        results_out.resize(B);

        // 1. CPU energy-valley split into flat chunk pool (byte-identical to CPU/MLX)
        struct ChunkJob {
            size_t clip_idx = 0;
            size_t span_idx = 0;
            const float *pcm = nullptr;
            size_t n_raw = 0;
            int L_pad = 0;
            int T0 = 0, T1 = 0, T2 = 0, T3 = 0;
        };
        std::vector<std::vector<std::string>> clip_texts(B);
        std::vector<ChunkJob> pool;
        pool.reserve(B);

        for (size_t ci = 0; ci < B; ++ci) {
            const size_t ns = n_samples_arr[ci];
            results_out[ci].audio_s = double(ns) / double(kSampleRate);
            if (ns == 0) {
                results_out[ci].chunks = 1;
                continue;
            }
            if (!pcm_ptrs[ci]) {
                err = "Null PCM pointer for non-empty clip " + std::to_string(ci);
                return false;
            }
            auto spans = split_audio_cohere_energy(pcm_ptrs[ci], ns);
            results_out[ci].chunks = spans.size();
            clip_texts[ci].resize(spans.size());
            for (size_t si = 0; si < spans.size(); ++si) {
                const size_t slen = spans[si].second - spans[si].first;
                if (slen == 0) continue;
                const size_t L = std::max<size_t>(slen, 160ULL);
                const size_t xp_len = L + size_t(kNfft);
                const int n_stft = int((xp_len - size_t(kNfft)) / size_t(kHopLen) + 1);
                const int T0 = std::max(1, std::min(n_stft, int(L / size_t(kHopLen))));
                if (T0 > kMaxMelFrames) {
                    err = "Chunk exceeds kMaxMelFrames (3600)";
                    return false;
                }
                const int T1 = (T0 - 1) / 2 + 1;
                const int T2 = (T1 - 1) / 2 + 1;
                const int T3 = (T2 - 1) / 2 + 1;
                if (T3 > kMaxEncFrames) {
                    err = "Subsampled encoder frames exceed kMaxEncFrames (512)";
                    return false;
                }
                ChunkJob cj;
                cj.clip_idx = ci;
                cj.span_idx = si;
                cj.pcm = pcm_ptrs[ci] + spans[si].first;
                cj.n_raw = slen;
                cj.L_pad = int(L);
                cj.T0 = T0; cj.T1 = T1; cj.T2 = T2; cj.T3 = T3;
                pool.push_back(cj);
            }
        }

        if (pool.empty()) return true;

        // Sort descending by length so nearby durations share each GPU microbatch (minimal padding)
        std::sort(pool.begin(), pool.end(), [](const ChunkJob &a, const ChunkJob &b) {
            if (a.T3 != b.T3) return a.T3 > b.T3;
            if (a.T0 != b.T0) return a.T0 > b.T0;
            if (a.clip_idx != b.clip_idx) return a.clip_idx < b.clip_idx;
            return a.span_idx < b.span_idx;
        });

        const float alpha1 = 1.0f, beta0 = 0.0f;
        const float enc_attn_scale = 1.0f / std::sqrt(float(enc_hd));
        const size_t enc_rot_dim = std::max<size_t>(size_t(kSubOutDim), size_t(enc_inter));
        const size_t enc_ab_dim = std::max<size_t>(size_t(enc_inter), size_t(2 * enc_h));

        size_t w_pos = 0;
        while (w_pos < pool.size()) {
            const int T3_cap = pool[w_pos].T3;
            const int rem = int(pool.size() - w_pos);

            // Dynamic VRAM budgeting: fits ENC=256 / DEC=1024 on H200 and auto-clamps on L4 (24 GiB) / T4 (16 GiB)
            size_t free_vram = 0, total_vram = 0;
            CHECK_CUDA(cudaMemGetInfo(&free_vram, &total_vram), err);
            const size_t raw_avail = free_vram + batch_ws.total_capacity();
            const size_t safety = 384ULL << 20;
            const size_t budget = (raw_avail > safety) ? size_t(0.84 * double(raw_avail - safety)) : (64ULL << 20);

            const int req_dec = (dec_batch_size_arg > 0) ? std::min(dec_batch_size_arg, 4096) : 1024;
            const int req_enc = (enc_batch_size_arg > 0) ? std::min(enc_batch_size_arg, 2048) : 256;
            int B_dec = std::min(rem, req_dec);
            int B_enc = std::min(B_dec, req_enc);
            int b_sub = std::min(B_enc, 8);

            auto est_bytes = [&](int bd, int be, int bs) -> size_t {
                const int T0_est = std::min(kMaxMelFrames, T3_cap * 8 + 8);
                const int T1_est = (T0_est - 1) / 2 + 1;
                const int T2_est = (T1_est - 1) / 2 + 1;
                const size_t kv_b = size_t(bd) * size_t(n_dec) *
                    (size_t(dec_heads) * size_t(T3_cap) + size_t(dec_kv_heads) * size_t(T_self_cap)) * size_t(dec_hd) * 4ULL;
                const size_t dec_b = size_t(bd) * (size_t(vocab_size) * 4ULL + size_t(6 * dec_h + 3 * dec_inter) * 2ULL);
                const size_t mel_b = size_t(be) * (size_t(T0_est) * 160ULL * 8ULL + size_t(T0_est) * (257ULL + 128ULL) * 4ULL + size_t(T0_est) * 128ULL * 2ULL);
                const size_t sub_b = size_t(bs) * 256ULL * (size_t(T1_est) * 64ULL + size_t(T2_est) * 32ULL) * 2ULL;
                const size_t enc_b = size_t(be) * size_t(T3_cap) *
                    (size_t(5 * enc_h + dec_h) + enc_rot_dim + 2ULL * enc_ab_dim) * 2ULL;
                return kv_b + dec_b + mel_b + sub_b + enc_b + (64ULL << 20);
            };

            while (B_dec > 1 && est_bytes(B_dec, B_enc, b_sub) > budget) {
                if (B_enc > 32) {
                    B_enc = std::max(32, B_enc / 2);
                    b_sub = std::min(b_sub, B_enc);
                } else if (B_dec > 1) {
                    B_dec = std::max(1, (B_dec * 3) / 4);
                    B_enc = std::min(B_enc, B_dec);
                    b_sub = std::min(b_sub, B_enc);
                } else {
                    break;
                }
            }
            while (B_enc > 1 && est_bytes(B_dec, B_enc, b_sub) > budget) {
                B_enc = std::max(1, B_enc / 2);
                b_sub = std::min(b_sub, B_enc);
            }
            while (b_sub > 1 && est_bytes(B_dec, B_enc, b_sub) > budget) {
                b_sub = std::max(1, b_sub / 2);
            }

            // Compute exact worst-case microbatch dimensions within this B_dec wave
            size_t max_sub_wav = 1, max_sub_frames = 1;
            int max_T0 = 1, max_T1 = 1, max_T2 = 1;
            for (int s0 = 0; s0 < B_dec; s0 += B_enc) {
                const int bc = std::min(B_enc, B_dec - s0);
                size_t sw = 0, sf = 0;
                for (int b = 0; b < bc; ++b) {
                    const ChunkJob &cj = pool[w_pos + size_t(s0 + b)];
                    sw += size_t(cj.L_pad);
                    sf += size_t(cj.T0);
                    max_T0 = std::max(max_T0, cj.T0);
                    max_T1 = std::max(max_T1, cj.T1);
                    max_T2 = std::max(max_T2, cj.T2);
                }
                max_sub_wav = std::max(max_sub_wav, sw);
                max_sub_frames = std::max(max_sub_frames, sf);
            }

            if (!layout_batch_workspace(B_dec, B_enc, b_sub, max_T0, max_T1, max_T2, T3_cap, T_self_cap,
                                        max_sub_wav, max_sub_frames, err)) {
                return false;
            }

            // -------------------------------------------------------------------------------------
            // Phase 1: Micro-batched GPU Mel + Streamed Subsampler + Conformer Encoder + Cross-KV
            // -------------------------------------------------------------------------------------
            auto t_enc0 = std::chrono::steady_clock::now();
            const size_t ck_layer_stride = size_t(B_dec) * size_t(dec_heads) * size_t(T3_cap) * size_t(dec_hd);

            for (int s0 = 0; s0 < B_dec; s0 += B_enc) {
                const int bc = std::min(B_enc, B_dec - s0);
                const int T3_blk = pool[w_pos + size_t(s0)].T3; // descending sort => max T3 in microbatch
                int T0_blk = 1;
                size_t tot_w = 0, tot_f = 0;
                for (int b = 0; b < bc; ++b) {
                    const ChunkJob &cj = pool[w_pos + size_t(s0 + b)];
                    tot_w += size_t(cj.L_pad);
                    tot_f += size_t(cj.T0);
                    T0_blk = std::max(T0_blk, cj.T0);
                }

                std::vector<float> h_wav_raw(tot_w, 0.0f);
                std::vector<int32_t> h_wav_off(static_cast<size_t>(bc)), h_wav_raw_len(static_cast<size_t>(bc)),
                                     h_wav_pad_len(static_cast<size_t>(bc));
                std::vector<int32_t> h_frame_clip, h_frame_lt;
                std::vector<int32_t> h_mel_foff(static_cast<size_t>(bc)), h_mel_nfr(static_cast<size_t>(bc));
                std::vector<int32_t> h_t0(static_cast<size_t>(bc)), h_t1(static_cast<size_t>(bc)),
                                     h_t2(static_cast<size_t>(bc)), h_t3(static_cast<size_t>(bc));
                h_frame_clip.reserve(tot_f);
                h_frame_lt.reserve(tot_f);

                size_t w_cur = 0;
                for (int b = 0; b < bc; ++b) {
                    const ChunkJob &cj = pool[w_pos + size_t(s0 + b)];
                    h_wav_off[size_t(b)] = int32_t(w_cur);
                    h_wav_raw_len[size_t(b)] = int32_t(cj.n_raw);
                    h_wav_pad_len[size_t(b)] = int32_t(cj.L_pad);
                    std::memcpy(&h_wav_raw[w_cur], cj.pcm, cj.n_raw * sizeof(float));
                    w_cur += size_t(cj.L_pad);

                    h_mel_foff[size_t(b)] = int32_t(h_frame_clip.size());
                    h_mel_nfr[size_t(b)] = int32_t(cj.T0);
                    for (int t = 0; t < cj.T0; ++t) {
                        h_frame_clip.push_back(b);
                        h_frame_lt.push_back(t);
                    }
                    h_t0[size_t(b)] = cj.T0;
                    h_t1[size_t(b)] = cj.T1;
                    h_t2[size_t(b)] = cj.T2;
                    h_t3[size_t(b)] = cj.T3;
                }

                StreamSyncOnExit mb_sync{stream, false};
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_wav_raw, h_wav_raw.data(), tot_w * sizeof(float), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_wav_off, h_wav_off.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_wav_raw_len, h_wav_raw_len.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_wav_pad_len, h_wav_pad_len.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_frame_clip, h_frame_clip.data(), tot_f * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_frame_local_t, h_frame_lt.data(), tot_f * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_mel_frame_off, h_mel_foff.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_mel_nframes, h_mel_nfr.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_sub_t0, h_t0.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_sub_t1, h_t1.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_sub_t2, h_t2.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_sub_t3, h_t3.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_enc_t3, h_t3.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);
                CHECK_CUDA(cudaMemcpyAsync(batch_ws.d_t3_slot + s0, h_t3.data(), size_t(bc) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), err);

                // 1a. Bit-identical Batched GPU Mel
                cohere_dither_batch_kernel<<<dim3(64, bc), 256, 0, stream>>>(
                    batch_ws.d_wav_raw, batch_ws.d_wav_off, batch_ws.d_wav_raw_len, batch_ws.d_wav_pad_len,
                    batch_ws.d_wav_dith, bc, kDefaultDither);
                cohere_stft_fft512_batch_kernel<<<int(tot_f), 256, 0, stream>>>(
                    batch_ws.d_wav_dith, batch_ws.d_wav_off, batch_ws.d_wav_pad_len,
                    batch_ws.d_frame_clip, batch_ws.d_frame_local_t,
                    d_win512, d_fft_tw_r, d_fft_tw_i, batch_ws.d_pwr_f32, int(tot_f));
                CHECK_CUDA(cudaGetLastError(), err);
                CHECK_CUBLAS(cublasSgemm(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    kMelBins, int(tot_f), kFftBins, &alpha1,
                    d_mel_fb, kFftBins,
                    batch_ws.d_pwr_f32, kFftBins,
                    &beta0, batch_ws.d_mel_f32, kMelBins), err);
                cohere_mel_log_norm_batch_kernel<<<dim3(kMelBins, bc), 256, 0, stream>>>(
                    batch_ws.d_mel_f32, batch_ws.d_mel_frame_off, batch_ws.d_mel_nframes,
                    batch_ws.d_mel_f16, bc, T0_blk);
                CHECK_CUDA(cudaGetLastError(), err);

                // 1b. Streamed Subsampler (b_sub <= 8 clips at a time) writing directly into d_enc_rot [bc, T3_blk, 4096]
                for (int sb = 0; sb < bc; sb += b_sub) {
                    const int nb = std::min(b_sub, bc - sb);
                    int T1_s = 1, T2_s = 1, T3_s = 1;
                    for (int k = 0; k < nb; ++k) {
                        T1_s = std::max(T1_s, h_t1[size_t(sb + k)]);
                        T2_s = std::max(T2_s, h_t2[size_t(sb + k)]);
                        T3_s = std::max(T3_s, h_t3[size_t(sb + k)]);
                    }
                    const half *mel_sub = batch_ws.d_mel_f16 + int64_t(sb) * T0_blk * kMelBins;
                    const int32_t *t0_sub = batch_ws.d_sub_t0 + sb;
                    const int32_t *t1_sub = batch_ws.d_sub_t1 + sb;
                    const int32_t *t2_sub = batch_ws.d_sub_t2 + sb;
                    const int32_t *t3_sub = batch_ws.d_sub_t3 + sb;

                    const int64_t tot0 = int64_t(nb) * 256LL * T1_s * 64LL;
                    conv2d_in1_k3s2_silu_batch_kernel<<<int((tot0 + 255) / 256), 256, 0, stream>>>(
                        mel_sub, t0_sub, t1_sub, d_pre_w[0], d_pre_b[0], batch_ws.d_sub_a, nb, T0_blk, 128, T1_s, 64);

                    const int64_t tot1 = int64_t(nb) * 256LL * T2_s * 32LL;
                    conv2d_dw256_k3s2_batch_kernel<<<int((tot1 + 255) / 256), 256, 0, stream>>>(
                        batch_ws.d_sub_a, t1_sub, t2_sub, d_pre_w[1], d_pre_b[1], batch_ws.d_sub_b, nb, T1_s, 64, T2_s, 32);
                    const int hw1 = T2_s * 32;
                    CHECK_CUBLAS(cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        hw1, 256, 256, &alpha1,
                        batch_ws.d_sub_b, CUDA_R_16F, hw1, int64_t(256) * hw1,
                        d_pre_w[2], CUDA_R_16F, 256, 0,
                        &beta0,
                        batch_ws.d_sub_a, CUDA_R_16F, hw1, int64_t(256) * hw1,
                        nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                    conv2d_pw256_bias_silu_masked_batch_kernel<<<int((tot1 + 255) / 256), 256, 0, stream>>>(
                        batch_ws.d_sub_a, d_pre_b[2], t2_sub, nb, T2_s, 32);

                    const int64_t tot2 = int64_t(nb) * 256LL * T3_s * 16LL;
                    conv2d_dw256_k3s2_batch_kernel<<<int((tot2 + 255) / 256), 256, 0, stream>>>(
                        batch_ws.d_sub_a, t2_sub, t3_sub, d_pre_w[3], d_pre_b[3], batch_ws.d_sub_b, nb, T2_s, 32, T3_s, 16);
                    const int hw2 = T3_s * 16;
                    CHECK_CUBLAS(cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        hw2, 256, 256, &alpha1,
                        batch_ws.d_sub_b, CUDA_R_16F, hw2, int64_t(256) * hw2,
                        d_pre_w[4], CUDA_R_16F, 256, 0,
                        &beta0,
                        batch_ws.d_sub_a, CUDA_R_16F, hw2, int64_t(256) * hw2,
                        nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), err);
                    conv2d_pw256_bias_silu_masked_batch_kernel<<<int((tot2 + 255) / 256), 256, 0, stream>>>(
                        batch_ws.d_sub_a, d_pre_b[4], t3_sub, nb, T3_s, 16);

                    const int64_t ng = int64_t(nb) * int64_t(T3_blk) * 64LL;
                    sub_nchw_to_tcf_fwht64_batch_kernel<<<int((ng + 7) / 8), 256, 0, stream>>>(
                        batch_ws.d_sub_a, t3_sub, batch_ws.d_enc_rot, sb, nb, T3_s, T3_blk);
                    CHECK_CUDA(cudaGetLastError(), err);
                }

                const int M_enc = bc * T3_blk;
                if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, pre_out, batch_ws.d_enc_x, M_enc, true, err)) return false;

                // 1c. 48/24-Layer Masked Batched Conformer Encoder
                const int64_t n_enc_elems = int64_t(M_enc) * enc_h;
                const int enc_add_blks = int((n_enc_elems + 255) / 256);
                const int enc_fwht_blks = int((int64_t(M_enc) * (enc_h >> 6) + 7) / 8);
                const int inter_fwht_blks = int((int64_t(M_enc) * (enc_inter >> 6) + 7) / 8);
                const int qkv_prep_blks = int((int64_t(M_enc) * 8LL + 7) / 8);

                for (int li = 0; li < n_enc; ++li) {
                    const auto &L = enc[size_t(li)];
                    // FFN1 (0.5 residual)
                    rmsnorm_fwht64_kernel<<<M_enc, 256, 0, stream>>>(batch_ws.d_enc_x, L.norm_ff1, batch_ws.d_enc_rot, enc_h, eps);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ff1_gate, batch_ws.d_enc_a, M_enc, false, err) ||
                        !lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ff1_up, batch_ws.d_enc_b, M_enc, false, err)) return false;
                    swiglu_bias_fwht64_kernel<<<inter_fwht_blks, 256, 0, stream>>>(
                        batch_ws.d_enc_a, L.ff1_gate.bias, batch_ws.d_enc_b, L.ff1_up.bias, batch_ws.d_enc_rot, M_enc, enc_inter);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ff1_down, batch_ws.d_enc_c, M_enc, true, err)) return false;
                    add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(batch_ws.d_enc_x, batch_ws.d_enc_c, enc_ff_scale, n_enc_elems);

                    // Bidirectional Self-Attention (Precomputed RoPE + Strict kt < T3[b] mask)
                    rmsnorm_fwht64_kernel<<<M_enc, 256, 0, stream>>>(batch_ws.d_enc_x, L.norm_attn, batch_ws.d_enc_rot, enc_h, eps);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.attn_q, batch_ws.d_enc_a, M_enc, false, err) ||
                        !lin_gemm_typed<half>(batch_ws.d_enc_rot, L.attn_k, batch_ws.d_enc_b, M_enc, false, err) ||
                        !lin_gemm_typed<half>(batch_ws.d_enc_rot, L.attn_v, batch_ws.d_enc_c, M_enc, false, err)) return false;
                    if (enc_hd == 160) {
                        enc_qkv_prep_batch_kernel<160><<<qkv_prep_blks, 256, 0, stream>>>(
                            batch_ws.d_enc_a, batch_ws.d_enc_b, batch_ws.d_enc_c,
                            L.q_norm, L.k_norm, d_enc_rope_cos, d_enc_rope_sin, batch_ws.d_enc_t3,
                            batch_ws.d_enc_q, batch_ws.d_enc_k, batch_ws.d_enc_v, bc, T3_blk, eps);
                        enc_sdpa_batch_kernel<160><<<qkv_prep_blks, 256, 0, stream>>>(
                            batch_ws.d_enc_q, batch_ws.d_enc_k, batch_ws.d_enc_v, batch_ws.d_enc_t3,
                            batch_ws.d_enc_a, bc, T3_blk, enc_attn_scale);
                    } else {
                        enc_qkv_prep_batch_kernel<96><<<qkv_prep_blks, 256, 0, stream>>>(
                            batch_ws.d_enc_a, batch_ws.d_enc_b, batch_ws.d_enc_c,
                            L.q_norm, L.k_norm, d_enc_rope_cos, d_enc_rope_sin, batch_ws.d_enc_t3,
                            batch_ws.d_enc_q, batch_ws.d_enc_k, batch_ws.d_enc_v, bc, T3_blk, eps);
                        enc_sdpa_batch_kernel<96><<<qkv_prep_blks, 256, 0, stream>>>(
                            batch_ws.d_enc_q, batch_ws.d_enc_k, batch_ws.d_enc_v, batch_ws.d_enc_t3,
                            batch_ws.d_enc_a, bc, T3_blk, enc_attn_scale);
                    }
                    fwht64_f16_kernel<<<enc_fwht_blks, 256, 0, stream>>>(batch_ws.d_enc_a, batch_ws.d_enc_rot, M_enc, enc_h);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.attn_o, batch_ws.d_enc_c, M_enc, true, err)) return false;
                    add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(batch_ws.d_enc_x, batch_ws.d_enc_c, 1.0f, n_enc_elems);

                    // Conformer ConvModule (pw1 -> GLU -> right-edge masked dw9 + SiLU + FWHT64 -> pw2)
                    rmsnorm_fwht64_kernel<<<M_enc, 256, 0, stream>>>(batch_ws.d_enc_x, L.norm_conv, batch_ws.d_enc_rot, enc_h, eps);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.conv_pw1, batch_ws.d_enc_a, M_enc, false, err)) return false;
                    conformer_glu_kernel<<<enc_add_blks, 256, 0, stream>>>(batch_ws.d_enc_a, L.conv_pw1.bias, batch_ws.d_enc_c, M_enc, enc_h);
                    conformer_dw9_silu_fwht64_batch_kernel<<<enc_fwht_blks, 256, 0, stream>>>(
                        batch_ws.d_enc_c, batch_ws.d_enc_t3, L.conv_dw_w, L.conv_dw_b, batch_ws.d_enc_rot, bc, T3_blk, enc_h);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.conv_pw2, batch_ws.d_enc_c, M_enc, true, err)) return false;
                    add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(batch_ws.d_enc_x, batch_ws.d_enc_c, 1.0f, n_enc_elems);

                    // FFN2 (0.5 residual)
                    rmsnorm_fwht64_kernel<<<M_enc, 256, 0, stream>>>(batch_ws.d_enc_x, L.norm_ff2, batch_ws.d_enc_rot, enc_h, eps);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ff2_gate, batch_ws.d_enc_a, M_enc, false, err) ||
                        !lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ff2_up, batch_ws.d_enc_b, M_enc, false, err)) return false;
                    swiglu_bias_fwht64_kernel<<<inter_fwht_blks, 256, 0, stream>>>(
                        batch_ws.d_enc_a, L.ff2_gate.bias, batch_ws.d_enc_b, L.ff2_up.bias, batch_ws.d_enc_rot, M_enc, enc_inter);
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ff2_down, batch_ws.d_enc_c, M_enc, true, err)) return false;
                    add_scaled_res_f16_kernel<<<enc_add_blks, 256, 0, stream>>>(batch_ws.d_enc_x, batch_ws.d_enc_c, enc_ff_scale, n_enc_elems);
                }

                // 1d. Final norm + encoder bridge -> Cross-KV into batch_ws slots [s0 .. s0 + bc - 1]
                rmsnorm_fwht64_kernel<<<M_enc, 256, 0, stream>>>(batch_ws.d_enc_x, d_enc_final_norm, batch_ws.d_enc_rot, enc_h, eps);
                if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, enc_bridge, batch_ws.d_enc_proj, M_enc, false, err)) return false;
                const int dec_proj_fwht_blks = int((int64_t(M_enc) * (dec_h >> 6) + 7) / 8);
                fwht64_f16_kernel<<<dec_proj_fwht_blks, 256, 0, stream>>>(batch_ws.d_enc_proj, batch_ws.d_enc_rot, M_enc, dec_h);
                for (int li = 0; li < n_dec; ++li) {
                    const auto &L = dec[size_t(li)];
                    if (!lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ca_k, batch_ws.d_enc_a, M_enc, false, err) ||
                        !lin_gemm_typed<half>(batch_ws.d_enc_rot, L.ca_v, batch_ws.d_enc_b, M_enc, false, err)) return false;
                    dec_cross_kv_prep_batch_kernel<<<qkv_prep_blks, 256, 0, stream>>>(
                        batch_ws.d_enc_a, batch_ws.d_enc_b, L.ca_k_norm, batch_ws.d_enc_t3,
                        batch_ws.d_cross_k + size_t(li) * ck_layer_stride,
                        batch_ws.d_cross_v + size_t(li) * ck_layer_stride,
                        s0, bc, T3_blk, T3_cap, eps);
                }
                CHECK_CUDA(cudaStreamSynchronize(stream), err);
                mb_sync.disarm = true;
            }
            const double enc_wave_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_enc0).count();

            // -------------------------------------------------------------------------------------
            // Phase 2: Batched 8/4-Layer GQA Decoder across all B_dec slots (active-slot compacted)
            // -------------------------------------------------------------------------------------
            auto t_dec0 = std::chrono::steady_clock::now();
            std::vector<int32_t> active_slots(static_cast<size_t>(B_dec));
            std::iota(active_slots.begin(), active_slots.end(), 0);
            std::vector<int32_t> h_tok(static_cast<size_t>(B_dec)), h_pos(static_cast<size_t>(B_dec)),
                                 h_nxt(static_cast<size_t>(B_dec), eos_id);

            for (size_t pi = 0; pi < prompt.size(); ++pi) {
                std::fill(h_tok.begin(), h_tok.end(), prompt[pi]);
                std::fill(h_pos.begin(), h_pos.end(), int32_t(pi));
                const bool need_lg = (pi + 1 == prompt.size());
                if (!run_dec_step_batch(B_dec, B_dec, T3_cap, T_self_cap,
                                        active_slots.data(), h_tok.data(), h_pos.data(),
                                        need_lg, strict_gemv, h_nxt.data(), err)) return false;
            }

            std::vector<std::vector<int>> slot_gen(static_cast<size_t>(B_dec));
            std::vector<int> slot_cap(static_cast<size_t>(B_dec));
            for (int s = 0; s < B_dec; ++s) {
                const int t3 = pool[w_pos + size_t(s)].T3;
                const int dyn_cap = std::min(clamped_tok, 2 * t3 + 16);
                slot_cap[size_t(s)] = std::min(dyn_cap, kMaxDecLen - int(prompt.size()) - 1);
                slot_gen[size_t(s)].reserve(size_t(std::min(slot_cap[size_t(s)], 128)));
            }

            int pos = int(prompt.size());
            while (!active_slots.empty() && pos < T_self_cap) {
                const int B_act = int(active_slots.size());
                std::vector<int32_t> next_slots, next_toks, next_pos;
                next_slots.reserve(size_t(B_act));
                next_toks.reserve(size_t(B_act));
                next_pos.reserve(size_t(B_act));

                for (int m = 0; m < B_act; ++m) {
                    const int slot = active_slots[size_t(m)];
                    const int tok = h_nxt[size_t(m)];
                    auto &g = slot_gen[size_t(slot)];
                    if (tok == eos_id || int(g.size()) >= slot_cap[size_t(slot)]) continue;
                    g.push_back(tok);

                    if (anti_loop) {
                        int loop_trim = 0;
                        const int gl = int(g.size());
                        for (int p = 1; p <= kLoopMaxPeriod; ++p) {
                            const int need = (p == 1 ? kLoopNeedP1 : (p == 2 ? kLoopNeedP2 : kLoopNeedP3));
                            if (gl >= p * need) {
                                bool ok = true;
                                for (int rep = 2; rep <= need && ok; ++rep) {
                                    for (int j = 0; j < p; ++j) {
                                        if (g[gl - rep * p + j] != g[gl - p + j]) { ok = false; break; }
                                    }
                                }
                                if (ok) { loop_trim = p * (need - 1); break; }
                            }
                        }
                        if (loop_trim > 0) {
                            g.resize(size_t(gl - loop_trim));
                            continue;
                        }
                    }

                    if (int(g.size()) < slot_cap[size_t(slot)]) {
                        next_slots.push_back(slot);
                        next_toks.push_back(tok);
                        next_pos.push_back(pos);
                    }
                }
                active_slots.swap(next_slots);
                if (active_slots.empty()) break;

                if (!run_dec_step_batch(B_dec, int(active_slots.size()), T3_cap, T_self_cap,
                                        active_slots.data(), next_toks.data(), next_pos.data(),
                                        true, strict_gemv, h_nxt.data(), err)) return false;
                ++pos;
            }
            const double dec_wave_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

            // Scatter decoded chunk texts & amortized timings back to clip slots
            const double enc_share = enc_wave_s / double(B_dec);
            const double dec_share = dec_wave_s / double(B_dec);
            for (int s = 0; s < B_dec; ++s) {
                const ChunkJob &cj = pool[w_pos + size_t(s)];
                clip_texts[cj.clip_idx][cj.span_idx] = vocab.decode(slot_gen[size_t(s)]);
                results_out[cj.clip_idx].tokens += int(slot_gen[size_t(s)].size());
                results_out[cj.clip_idx].enc_s += enc_share;
                results_out[cj.clip_idx].dec_s += dec_share;
            }

            w_pos += size_t(B_dec);
        }

        // Reassemble multi-chunk transcripts with CJK/Kana space awareness (fixes lang=auto on ja/zh!)
        for (size_t ci = 0; ci < B; ++ci) {
            std::string full_text;
            for (const std::string &ct : clip_texts[ci]) {
                if (ct.empty()) continue;
                if (!full_text.empty() && !should_omit_chunk_space(lang, full_text, ct)) {
                    full_text.push_back(' ');
                }
                full_text += ct;
            }
            results_out[ci].text = std::move(full_text);
        }
        return true;
    }

    bool transcribe_pcm_json(
        const float *pcm,
        size_t n_samples,
        const std::string &lang,
        const std::string &mode,
        bool pnc,
        int max_tokens,
        std::string &out_json,
        std::string &err
    ) {
        const float *ptrs[1] = { pcm };
        const size_t lens[1] = { n_samples };
        std::vector<CohereBatchItemResult> res;
        if (!transcribe_pcm_batch(ptrs, lens, 1, lang, mode, pnc, max_tokens, 1, 1, true, true, res, err)) {
            return false;
        }
        const auto &r = res[0];
        const double tot_s = r.enc_s + r.dec_s;
        const double rtfx = r.audio_s / std::max(tot_s, 1e-9);
        out_json = format_cohere_result_json(r.text, r.audio_s, r.enc_s, r.dec_s, tot_s, rtfx, r.tokens, r.chunks);
        return true;
    }
};

} // namespace cuckoo_cohere
