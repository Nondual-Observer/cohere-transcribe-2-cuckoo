/*
 * cohere_selftest.cuh - Weight-free on-device verification of all Cohere CUDA kernels
 * ===================================================================================
 * Fixes all Audit [P1] #3 findings:
 *   - Saves & restores process-global __constant__ c_lut16[16] via RAII (never clobbers live models)
 *   - Reports [PASS] ONLY when every single test passes and [FAIL] otherwise
 *   - Covers BOTH I8 and U4 GEMV, strict batched GEMV (0.0 diff vs M=1), GPU Mel vs CPU Mel,
 *     streamed Subsampler (cublas pw256 + right-edge mask), Conformer dw9 right-edge mask,
 *     UTF-8 sanitizer, CJK chunk join, and locale-invariant JSON formatting.
 */
#pragma once

#include "cohere_engine.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cuckoo_cohere {

struct CohereLut16Guard {
    float saved[16] = {};
    bool ok = false;
    CohereLut16Guard() { ok = (cudaMemcpyFromSymbol(saved, c_lut16, sizeof(saved)) == cudaSuccess); }
    ~CohereLut16Guard() { if (ok) cudaMemcpyToSymbol(c_lut16, saved, sizeof(saved)); }
};

inline bool run_cohere_self_test_impl(int device_id, std::string &report) {
    cudaDeviceProp prop{};
    if (cudaSetDevice(device_id) != cudaSuccess || cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        report = "[FAIL] CUDA device unavailable";
        return false;
    }

    CohereLut16Guard lut_guard;
    const float s63[16] = {
        -1.0f, -0.76462f, -0.60124f, -0.46844f, -0.35224f, -0.24589f, -0.14543f, -0.04814f,
         0.04814f, 0.14543f, 0.24589f, 0.35224f, 0.46844f, 0.60124f, 0.76462f, 1.0f
    };
    if (cudaMemcpyToSymbol(c_lut16, s63, sizeof(s63)) != cudaSuccess) {
        report = "[FAIL] cudaMemcpyToSymbol failed";
        return false;
    }

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        report = "[FAIL] cublasCreate failed";
        return false;
    }

    // 1. I8 & U4 GEMV vs Embed inverse-FWHT + Strict Batched GEMV (M=7 vs M=1 bit-exact)
    const int R = 64, C = 1024, ng = C / 64, M_bg = 7;
    std::vector<half> hx(C), hsc(R * ng);
    std::vector<int8_t> hi8(R * C);
    std::vector<uint8_t> hu4(R * (C / 2));
    for (int i = 0; i < C; ++i) hx[i] = __float2half(0.1f * std::sin(0.37f * i));
    for (int r = 0; r < R; ++r) {
        for (int g = 0; g < ng; ++g) hsc[r * ng + g] = __float2half(0.05f + 0.01f * ((r + g) % 5));
        for (int c = 0; c < C; ++c) hi8[r * C + c] = int8_t(((r * 17 + c * 31) % 251) - 125);
        for (int c = 0; c < C / 2; ++c) hu4[r * (C / 2) + c] = uint8_t(((r * 13 + c * 7) & 0xF) | (((r * 19 + c * 11) & 0xF) << 4));
    }
    std::vector<half> hxb(size_t(M_bg) * C);
    for (int m = 0; m < M_bg; ++m) {
        for (int c = 0; c < C; ++c) hxb[size_t(m) * C + c] = (m == 4) ? hx[c] : __float2half(0.15f * std::cos(0.13f * float((m + 1) * (c + 1))));
    }

    half *dx = nullptr, *dxr = nullptr, *dxb = nullptr, *dxbr = nullptr, *dsc = nullptr, *demb = nullptr;
    int8_t *di8 = nullptr;
    uint8_t *du4 = nullptr;
    float *dy = nullptr, *dyb = nullptr;
    cudaMalloc(&dx, C * sizeof(half));
    cudaMalloc(&dxr, C * sizeof(half));
    cudaMalloc(&dxb, hxb.size() * sizeof(half));
    cudaMalloc(&dxbr, hxb.size() * sizeof(half));
    cudaMalloc(&di8, R * C);
    cudaMalloc(&du4, hu4.size());
    cudaMalloc(&dsc, R * ng * sizeof(half));
    cudaMalloc(&demb, C * sizeof(half));
    cudaMalloc(&dy, R * sizeof(float));
    cudaMalloc(&dyb, size_t(M_bg) * R * sizeof(float));
    cudaMemcpy(dx, hx.data(), C * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dxb, hxb.data(), hxb.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(di8, hi8.data(), R * C, cudaMemcpyHostToDevice);
    cudaMemcpy(du4, hu4.data(), hu4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, hsc.data(), R * ng * sizeof(half), cudaMemcpyHostToDevice);

    permute_i8_planar32_kernel<<<(R * ng + 7) / 8, 256>>>(di8, R * ng);
    fwht64_f16_kernel<<<(ng + 7) / 8, 256>>>(dx, dxr, 1, C);
    fwht64_f16_kernel<<<(M_bg * ng + 7) / 8, 256>>>(dxb, dxbr, M_bg, C);

    int32_t tok3 = 3;
    int32_t *d_tok3 = nullptr;
    cudaMalloc(&d_tok3, sizeof(int32_t));
    cudaMemcpy(d_tok3, &tok3, sizeof(int32_t), cudaMemcpyHostToDevice);

    gemv_i8_planar32_batch_kernel<true><<<dim3(R / 8, 1), 256, C * sizeof(half)>>>(dxr, di8, dsc, nullptr, dy, 1, R, C);
    gemv_i8_planar32_batch_kernel<true><<<dim3(R / 8, M_bg), 256, C * sizeof(half)>>>(dxbr, di8, dsc, nullptr, dyb, M_bg, R, C);
    embed_lookup_q_batch_kernel<<<dim3((ng + 7) / 8, 1), 256>>>(di8, dsc, d_tok3, demb, 1, C, R, true);
    std::vector<float> hy_i8(R), hyb_i8(size_t(M_bg) * R);
    std::vector<half> hemb(C);
    cudaMemcpy(hy_i8.data(), dy, R * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hyb_i8.data(), dyb, hyb_i8.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hemb.data(), demb, C * sizeof(half), cudaMemcpyDeviceToHost);

    double dot_i8_ref = 0.0;
    for (int i = 0; i < C; ++i) dot_i8_ref += double(__half2float(hemb[i])) * double(__half2float(hx[i]));
    double d_i8 = std::abs(dot_i8_ref - double(hy_i8[3]));

    gemv_u4_planar32_batch_kernel<true><<<dim3(R / 8, 1), 256, C * sizeof(half)>>>(dxr, du4, dsc, nullptr, dy, 1, R, C);
    gemv_u4_planar32_batch_kernel<true><<<dim3(R / 8, M_bg), 256, C * sizeof(half)>>>(dxbr, du4, dsc, nullptr, dyb, M_bg, R, C);
    embed_lookup_q_batch_kernel<<<dim3((ng + 7) / 8, 1), 256>>>(du4, dsc, d_tok3, demb, 1, C, R, false);
    std::vector<float> hy_u4(R), hyb_u4(size_t(M_bg) * R);
    cudaMemcpy(hy_u4.data(), dy, R * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hyb_u4.data(), dyb, hyb_u4.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hemb.data(), demb, C * sizeof(half), cudaMemcpyDeviceToHost);

    double dot_u4_ref = 0.0;
    for (int i = 0; i < C; ++i) dot_u4_ref += double(__half2float(hemb[i])) * double(__half2float(hx[i]));
    double d_u4 = std::abs(dot_u4_ref - double(hy_u4[3]));

    float d_bgemv = 0.0f;
    for (int r = 0; r < R; ++r) {
        d_bgemv = std::max(d_bgemv, std::fabs(hyb_i8[size_t(4) * R + r] - hy_i8[r]));
        d_bgemv = std::max(d_bgemv, std::fabs(hyb_u4[size_t(4) * R + r] - hy_u4[r]));
    }
    cudaFree(dx); cudaFree(dxr); cudaFree(dxb); cudaFree(dxbr); cudaFree(di8); cudaFree(du4);
    cudaFree(dsc); cudaFree(demb); cudaFree(dy); cudaFree(dyb); cudaFree(d_tok3);

    // 2. Batched GPU Cohere Mel (B=2 mixed lengths: 960 and 640 samples) vs CPU extract_mel_cohere_f16_cpu
    float d_gpu_mel = 0.0f;
    {
        std::vector<float> win512(512, 0.0f), mel_fb(kMelBins * kFftBins, 0.0f), tw_r(512), tw_i(512);
        for (int n = 0; n < 400; ++n) win512[56 + n] = float(0.5 * (1.0 - std::cos(6.28318530717958647692 * n / 399.0)));
        for (int m = 0; m < kMelBins; ++m) mel_fb[size_t(m) * kFftBins + (m % 250) + 1] = 1.0f;
        fill_fft512_twiddles_host(tw_r.data(), tw_i.data());

        std::vector<float> w0(960), w1(640);
        for (int i = 0; i < 960; ++i) w0[i] = 0.35f * std::sin(float(i) * 0.13f);
        for (int i = 0; i < 640; ++i) w1[i] = 0.25f * std::cos(float(i) * 0.21f);
        std::vector<half> ref0, ref1;
        int T0_0 = extract_mel_cohere_f16_cpu(w0.data(), w0.size(), win512.data(), mel_fb.data(), ref0, kDefaultDither);
        int T0_1 = extract_mel_cohere_f16_cpu(w1.data(), w1.size(), win512.data(), mel_fb.data(), ref1, kDefaultDither);

        std::vector<float> wcat(960 + 640);
        std::memcpy(wcat.data(), w0.data(), 960 * sizeof(float));
        std::memcpy(wcat.data() + 960, w1.data(), 640 * sizeof(float));
        const int32_t woff[2] = { 0, 960 }, wrlen[2] = { 960, 640 }, wplen[2] = { 960, 640 };
        const int32_t mfo[2] = { 0, T0_0 }, mfn[2] = { T0_0, T0_1 };
        std::vector<int32_t> fc, fl;
        for (int t = 0; t < T0_0; ++t) { fc.push_back(0); fl.push_back(t); }
        for (int t = 0; t < T0_1; ++t) { fc.push_back(1); fl.push_back(t); }
        const int tot_f = T0_0 + T0_1;

        float *dw_r = nullptr, *dw_d = nullptr, *d_win = nullptr, *d_tr = nullptr, *d_ti = nullptr, *d_fb = nullptr, *d_pwr = nullptr, *d_mf32 = nullptr;
        int32_t *d_wo = nullptr, *d_wrl = nullptr, *d_wpl = nullptr, *d_fc = nullptr, *d_fl = nullptr, *d_mfo = nullptr, *d_mfn = nullptr;
        half *d_mf16 = nullptr;
        cudaMalloc(&dw_r, wcat.size() * sizeof(float));
        cudaMalloc(&dw_d, wcat.size() * sizeof(float));
        cudaMalloc(&d_win, 512 * sizeof(float));
        cudaMalloc(&d_tr, 512 * sizeof(float));
        cudaMalloc(&d_ti, 512 * sizeof(float));
        cudaMalloc(&d_fb, mel_fb.size() * sizeof(float));
        cudaMalloc(&d_pwr, size_t(tot_f) * kFftBins * sizeof(float));
        cudaMalloc(&d_mf32, size_t(tot_f) * kMelBins * sizeof(float));
        cudaMalloc(&d_mf16, size_t(2) * T0_0 * kMelBins * sizeof(half));
        cudaMalloc(&d_wo, 8); cudaMalloc(&d_wrl, 8); cudaMalloc(&d_wpl, 8);
        cudaMalloc(&d_fc, size_t(tot_f) * 4); cudaMalloc(&d_fl, size_t(tot_f) * 4);
        cudaMalloc(&d_mfo, 8); cudaMalloc(&d_mfn, 8);

        cudaMemcpy(dw_r, wcat.data(), wcat.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_win, win512.data(), 512 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tr, tw_r.data(), 512 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ti, tw_i.data(), 512 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fb, mel_fb.data(), mel_fb.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wo, woff, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wrl, wrlen, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wpl, wplen, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fc, fc.data(), size_t(tot_f) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_fl, fl.data(), size_t(tot_f) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mfo, mfo, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_mfn, mfn, 8, cudaMemcpyHostToDevice);

        const float a1 = 1.0f, b0 = 0.0f;
        cohere_dither_batch_kernel<<<dim3(16, 2), 256>>>(dw_r, d_wo, d_wrl, d_wpl, dw_d, 2, kDefaultDither);
        cohere_stft_fft512_batch_kernel<<<tot_f, 256>>>(dw_d, d_wo, d_wpl, d_fc, d_fl, d_win, d_tr, d_ti, d_pwr, tot_f);
        cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, kMelBins, tot_f, kFftBins, &a1, d_fb, kFftBins, d_pwr, kFftBins, &b0, d_mf32, kMelBins);
        cohere_mel_log_norm_batch_kernel<<<dim3(kMelBins, 2), 256>>>(d_mf32, d_mfo, d_mfn, d_mf16, 2, T0_0);

        std::vector<half> h_mf16(size_t(2) * T0_0 * kMelBins);
        cudaMemcpy(h_mf16.data(), d_mf16, h_mf16.size() * sizeof(half), cudaMemcpyDeviceToHost);
        for (int i = 0; i < T0_0 * kMelBins; ++i) d_gpu_mel = std::max(d_gpu_mel, std::fabs(__half2float(h_mf16[size_t(i)]) - __half2float(ref0[size_t(i)])));
        for (int i = 0; i < T0_1 * kMelBins; ++i) d_gpu_mel = std::max(d_gpu_mel, std::fabs(__half2float(h_mf16[size_t(T0_0 * kMelBins + i)]) - __half2float(ref1[size_t(i)])));
        for (int i = T0_1 * kMelBins; i < T0_0 * kMelBins; ++i) d_gpu_mel = std::max(d_gpu_mel, std::fabs(__half2float(h_mf16[size_t(T0_0 * kMelBins + i)])));

        cudaFree(dw_r); cudaFree(dw_d); cudaFree(d_win); cudaFree(d_tr); cudaFree(d_ti); cudaFree(d_fb);
        cudaFree(d_pwr); cudaFree(d_mf32); cudaFree(d_mf16);
        cudaFree(d_wo); cudaFree(d_wrl); cudaFree(d_wpl); cudaFree(d_fc); cudaFree(d_fl); cudaFree(d_mfo); cudaFree(d_mfn);
    }

    // 3. TensorCore pw256 GEMM + Right-Edge Masking + Conformer dw9 Zero-Bleed Verification
    float d_pw256 = 0.0f, d_dw9_mask = 0.0f;
    {
        const int nb = 2, H_s = 12, W_s = 16, HW = H_s * W_s;
        const int32_t h_cur[2] = { 12, 7 };
        std::vector<half> h_x(size_t(nb) * 256 * HW), h_w(256 * 256), h_y(size_t(nb) * 256 * HW);
        std::vector<float> h_b(256);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2half(0.15f * std::sin(float(i + 1) * 0.03f));
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = __float2half(0.08f * std::cos(float(i + 3) * 0.07f));
        for (int c = 0; c < 256; ++c) h_b[c] = 0.25f + 0.01f * float(c % 11);

        half *dxp = nullptr, *dwp = nullptr, *dyp = nullptr;
        float *dbp = nullptr; int32_t *dhc = nullptr;
        cudaMalloc(&dxp, h_x.size() * sizeof(half));
        cudaMalloc(&dwp, h_w.size() * sizeof(half));
        cudaMalloc(&dyp, h_y.size() * sizeof(half));
        cudaMalloc(&dbp, 256 * sizeof(float));
        cudaMalloc(&dhc, 8);
        cudaMemcpy(dxp, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dwp, h_w.data(), h_w.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(dbp, h_b.data(), 256 * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dhc, h_cur, 8, cudaMemcpyHostToDevice);

        const float a1 = 1.0f, b0 = 0.0f;
        cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            HW, 256, 256, &a1,
            dxp, CUDA_R_16F, HW, int64_t(256) * HW,
            dwp, CUDA_R_16F, 256, 0,
            &b0,
            dyp, CUDA_R_16F, HW, int64_t(256) * HW,
            nb, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        conv2d_pw256_bias_silu_masked_batch_kernel<<<int((int64_t(nb) * 256 * HW + 255) / 256), 256>>>(dyp, dbp, dhc, nb, H_s, W_s);
        cudaMemcpy(h_y.data(), dyp, h_y.size() * sizeof(half), cudaMemcpyDeviceToHost);

        for (int b = 0; b < nb; ++b) {
            for (int co = 0; co < 16; ++co) {
                for (int oh = 0; oh < H_s; ++oh) {
                    int ow = (co + oh) % W_s;
                    int hw = oh * W_s + ow;
                    float got = __half2float(h_y[(size_t(b) * 256 + co) * HW + hw]);
                    if (oh >= h_cur[b]) {
                        d_pw256 = std::max(d_pw256, std::fabs(got));
                    } else {
                        double acc = h_b[co];
                        for (int ci = 0; ci < 256; ++ci) {
                            acc += double(__half2float(h_x[(size_t(b) * 256 + ci) * HW + hw])) *
                                   double(__half2float(h_w[size_t(co) * 256 + ci]));
                        }
                        double ref = acc / (1.0 + std::exp(-acc));
                        d_pw256 = std::max(d_pw256, float(std::fabs(double(got) - ref)));
                    }
                }
            }
        }
        cudaFree(dxp); cudaFree(dwp); cudaFree(dyp); cudaFree(dbp); cudaFree(dhc);

        // Conformer dw9 right-edge masking: poison pad frames of clip 1 with +50.0, verify zero bleed into valid t=6 & zero pad output
        const int D_dw = 128, T_s = 12;
        const int32_t t3_v[2] = { 12, 7 };
        std::vector<half> hx_dw(size_t(2) * T_s * D_dw), hw_dw(size_t(D_dw) * 9);
        std::vector<float> hb_dw(D_dw, 1.25f); // strong non-zero bias => SiLU(bias) != 0!
        for (size_t i = 0; i < hx_dw.size(); ++i) hx_dw[i] = __float2half(0.2f * std::sin(float(i + 1) * 0.11f));
        for (int t = 7; t < T_s; ++t) {
            for (int d = 0; d < D_dw; ++d) hx_dw[(size_t(1) * T_s + t) * D_dw + d] = __float2half(50.0f);
        }
        for (size_t i = 0; i < hw_dw.size(); ++i) hw_dw[i] = __float2half(0.25f);

        half *ddx = nullptr, *ddw = nullptr, *ddy1 = nullptr, *ddy2 = nullptr;
        float *ddb = nullptr; int32_t *dt3 = nullptr;
        cudaMalloc(&ddx, hx_dw.size() * sizeof(half));
        cudaMalloc(&ddw, hw_dw.size() * sizeof(half));
        cudaMalloc(&ddy1, hx_dw.size() * sizeof(half));
        cudaMalloc(&ddy2, hx_dw.size() * sizeof(half));
        cudaMalloc(&ddb, D_dw * sizeof(float));
        cudaMalloc(&dt3, 8);
        cudaMemcpy(ddx, hx_dw.data(), hx_dw.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(ddw, hw_dw.data(), hw_dw.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(ddb, hb_dw.data(), D_dw * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dt3, t3_v, 8, cudaMemcpyHostToDevice);

        conformer_dw9_silu_fwht64_batch_kernel<<<(2 * T_s * (D_dw / 64) + 7) / 8, 256>>>(ddx, dt3, ddw, ddb, ddy1, 2, T_s, D_dw);
        // Zero out pad frames of input and re-run: clip 1 valid frames [0..6] must be BIT-EXACT!
        for (int t = 7; t < T_s; ++t) {
            for (int d = 0; d < D_dw; ++d) hx_dw[(size_t(1) * T_s + t) * D_dw + d] = __float2half(0.0f);
        }
        cudaMemcpy(ddx, hx_dw.data(), hx_dw.size() * sizeof(half), cudaMemcpyHostToDevice);
        conformer_dw9_silu_fwht64_batch_kernel<<<(2 * T_s * (D_dw / 64) + 7) / 8, 256>>>(ddx, dt3, ddw, ddb, ddy2, 2, T_s, D_dw);

        std::vector<half> hy1(hx_dw.size()), hy2(hx_dw.size());
        cudaMemcpy(hy1.data(), ddy1, hy1.size() * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(hy2.data(), ddy2, hy2.size() * sizeof(half), cudaMemcpyDeviceToHost);
        for (int t = 0; t < 7; ++t) {
            for (int d = 0; d < D_dw; ++d) {
                d_dw9_mask = std::max(d_dw9_mask, std::fabs(__half2float(hy1[(T_s + t) * D_dw + d]) - __half2float(hy2[(T_s + t) * D_dw + d])));
            }
        }
        for (int t = 7; t < T_s; ++t) {
            for (int d = 0; d < D_dw; ++d) d_dw9_mask = std::max(d_dw9_mask, std::fabs(__half2float(hy1[(T_s + t) * D_dw + d])));
        }
        cudaFree(ddx); cudaFree(ddw); cudaFree(ddy1); cudaFree(ddy2); cudaFree(ddb); cudaFree(dt3);
    }

    // 4. UTF-8 sanitizer, CJK chunk join, and locale-invariant JSON formatting check
    std::string bad("ok\xC0\xAF\xFF\x00""end", 9);
    bool utf8_ok = (sanitize_utf8(bad) == std::string("ok\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD""end"));
    bool cjk_ok = should_omit_chunk_space("auto", "hello", "\xE3\x81\x93\xE3\x82\x93") &&
                  !should_omit_chunk_space("auto", "hello", "world") &&
                  !should_omit_chunk_space("auto", "\xEC\x95\x88\xEB\x85\x95", "\xED\x95\x98\xEC\x84\xB8\xEC\x9A\x94");
    std::string js_chk = format_cohere_result_json("hi", 1.25, 0.01, 0.02, 0.03, 41.67, 5, 1);
    JsonVal parsed_chk;
    JsonParser jp_chk(js_chk.data(), js_chk.size());
    bool json_ok = jp_chk.parse(parsed_chk) && (js_chk.find("\"audio_s\":1.2500") != std::string::npos);

    bool sync_ok = (cudaDeviceSynchronize() == cudaSuccess);
    cublasDestroy(cublas);

    bool ok = sync_ok && (d_i8 < 5e-3) && (d_u4 < 5e-3) && (d_bgemv == 0.0f) &&
              (d_gpu_mel < 5e-3f) && (d_pw256 < 5e-3f) && (d_dw9_mask == 0.0f) &&
              utf8_ok && cjk_ok && json_ok;

    char msg[512];
    std::snprintf(
        msg, sizeof(msg),
        "[%s] Cohere CUDA C++17 (%s | sm_%d%d): I8=%.6f U4=%.6f BGEMV=%g | GPU_MEL=%g | PW256=%g DW9_MASK=%g | UTF8=%s CJK=%s JSON=%s",
        ok ? "PASS" : "FAIL", prop.name, prop.major, prop.minor,
        d_i8, d_u4, d_bgemv, d_gpu_mel, d_pw256, d_dw9_mask,
        utf8_ok ? "OK" : "FAIL", cjk_ok ? "OK" : "FAIL", json_ok ? "OK" : "FAIL");
    report = msg;
    return ok;
}

} // namespace cuckoo_cohere
