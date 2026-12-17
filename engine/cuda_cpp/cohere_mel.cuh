/*
 * cohere_mel.cuh - Bit-identical CPU reference and Batched GPU Cohere Mel Extractor
 * =================================================================================
 * Matches Cohere Transcribe 2.0 / NeMo AudioToMelSpectrogramPreprocessor:
 *   - Counter-based SplitMix64 Box-Muller dither seeded by L = max(n_samples, 160)
 *   - Preemphasis 0.97 (non-in-place on GPU, exact match to backward CPU sweep)
 *   - 256-sample zero padding on both ends + 400-sample window centered at [56:456]
 *   - Exact 9-stage radix-2 float FFT-512 with precomputed twiddles (matches CPU bit-for-bit)
 *   - Mel filterbank dot [128, 257] + log(max(acc, 0) + 2^-24)
 *   - Per-feature FP64 mean/std (ddof = 1, eps = 1e-5) strictly over valid frames t < T_len[b]
 *     with trailing pad positions [T_len[b] .. T_stride) zeroed to 0.0h.
 */
#pragma once

#include "cohere_arch.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cuckoo_cohere {

// =================================================================================================
// Host Reference Implementation (kept for bit-exact GPU self-test verification)
// =================================================================================================

inline void fill_fft512_twiddles_host(float *tw_r, float *tw_i) {
    // Indexed by (half + j) for half in {1, 2, 4, 8, 16, 32, 64, 128, 256}, 0 <= j < half
    tw_r[0] = 1.0f;
    tw_i[0] = 0.0f;
    const double pi = 3.14159265358979323846;
    for (int len = 2; len <= 512; len <<= 1) {
        double ang = -2.0 * pi / double(len);
        float wlen_r = float(std::cos(ang));
        float wlen_i = float(std::sin(ang));
        int half = len >> 1;
        float wr = 1.0f, wi = 0.0f;
        for (int j = 0; j < half; ++j) {
            tw_r[half + j] = wr;
            tw_i[half + j] = wi;
            float nwr = wr * wlen_r - wi * wlen_i;
            wi = wr * wlen_i + wi * wlen_r;
            wr = nwr;
        }
    }
}

inline void fft512_radix2_cpu(float *re, float *im) {
    for (int i = 1, j = 0; i < 512; ++i) {
        int bit = 256;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    const double pi = 3.14159265358979323846;
    for (int len = 2; len <= 512; len <<= 1) {
        double ang = -2.0 * pi / double(len);
        float wlen_r = float(std::cos(ang));
        float wlen_i = float(std::sin(ang));
        int half = len >> 1;
        for (int i = 0; i < 512; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (int j = 0; j < half; ++j) {
                int u = i + j, v = i + j + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
            }
        }
    }
}

inline void apply_deterministic_dither_cpu(float *wav, size_t L, float dither) {
    if (!(dither > 0.0f) || L == 0) return;
    uint64_t st = uint64_t(L) ^ 0x9E3779B97F4A7C15ULL;
    auto next_u01 = [&]() -> double {
        st += 0x9E3779B97F4A7C15ULL;
        uint64_t z = st;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return (double(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    };
    for (size_t i = 0; i < L; i += 2) {
        double u1 = std::max(next_u01(), 1e-15);
        double u2 = next_u01();
        double r = std::sqrt(-2.0 * std::log(u1));
        double th = 6.28318530717958647692 * u2;
        wav[i] += dither * float(r * std::cos(th));
        if (i + 1 < L) wav[i + 1] += dither * float(r * std::sin(th));
    }
}

inline int extract_mel_cohere_f16_cpu(
    const float *pcm,
    size_t n_samples,
    const float *win512,
    const float *mel_fb,
    std::vector<half> &out_mel_f16,
    float dither = kDefaultDither
) {
    size_t L = std::max<size_t>(n_samples, 160);
    std::vector<float> x(L, 0.0f);
    for (size_t i = 0; i < n_samples; ++i) x[i] = std::isfinite(pcm[i]) ? pcm[i] : 0.0f;
    apply_deterministic_dither_cpu(x.data(), L, dither);
    for (size_t i = L - 1; i >= 1; --i) {
        x[i] = x[i] - kPreemphasis * x[i - 1];
    }
    const size_t pad = kNfft / 2;
    std::vector<float> xp(L + 2 * pad, 0.0f);
    std::memcpy(xp.data() + pad, x.data(), L * sizeof(float));

    int n_stft = int((xp.size() - kNfft) / kHopLen + 1);
    int T = std::max(1, std::min(n_stft, int(L / kHopLen)));
    if (T > kMaxMelFrames) return -1;

    std::vector<float> mel(size_t(T) * kMelBins, 0.0f);
    float re[512], im[512], pwr[257];
    for (int t = 0; t < T; ++t) {
        const float *fr = xp.data() + size_t(t) * kHopLen;
        for (int i = 0; i < 512; ++i) {
            re[i] = fr[i] * win512[i];
            im[i] = 0.0f;
        }
        fft512_radix2_cpu(re, im);
        for (int k = 0; k < 257; ++k) pwr[k] = re[k] * re[k] + im[k] * im[k];
        float *mrow = mel.data() + size_t(t) * kMelBins;
        for (int m = 0; m < kMelBins; ++m) {
            const float *fb = mel_fb + size_t(m) * kFftBins;
            float acc = 0.0f;
            for (int k = 0; k < kFftBins; ++k) acc += fb[k] * pwr[k];
            mrow[m] = std::log(std::max(acc, 0.0f) + kLogZeroGuard);
        }
    }

    out_mel_f16.resize(size_t(T) * kMelBins);
    for (int m = 0; m < kMelBins; ++m) {
        double mean = 0.0;
        for (int t = 0; t < T; ++t) mean += double(mel[size_t(t) * kMelBins + m]);
        mean /= double(T);
        double std_v = 0.0;
        if (T > 1) {
            double var = 0.0;
            for (int t = 0; t < T; ++t) {
                double d = double(mel[size_t(t) * kMelBins + m]) - mean;
                var += d * d;
            }
            std_v = std::sqrt(var / double(T - 1));
        }
        double inv = 1.0 / (std_v + double(kMelNormEps));
        for (int t = 0; t < T; ++t) {
            float v = float((double(mel[size_t(t) * kMelBins + m]) - mean) * inv);
            out_mel_f16[size_t(t) * kMelBins + m] = __float2half(v);
        }
    }
    return T;
}

// =================================================================================================
// Batched GPU Cohere Mel Kernels (Bit-identical SplitMix64 dither + radix-2 FFT512 + FP64 ddof=1)
// =================================================================================================

__device__ __forceinline__ double splitmix64_u01_dev(uint64_t st) {
    uint64_t z = st;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (double(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

/**
 * Counter-based parallel SplitMix64 Box-Muller dither + NaN/Inf sanitization (`grid = (blocks, B_enc)`, `block = 256`).
 * Exact match to sequential `apply_deterministic_dither_cpu` for every sample `0 .. L-1`.
 */
__global__ void cohere_dither_batch_kernel(
    const float *__restrict__ wav_raw,        // packed by wav_off[b] (stride wav_pad_len[b])
    const int32_t *__restrict__ wav_off,      // [B_enc]
    const int32_t *__restrict__ wav_raw_len,  // [B_enc]
    const int32_t *__restrict__ wav_pad_len,  // [B_enc], L = max(raw_len, 160)
    float *__restrict__ wav_dith,             // packed same offsets as wav_raw
    int B_enc,
    float dither
) {
    const int b = blockIdx.y;
    if (b >= B_enc) return;
    const int off = __ldg(&wav_off[b]);
    const int n_raw = __ldg(&wav_raw_len[b]);
    const int L = __ldg(&wav_pad_len[b]);
    const float *src = wav_raw + off;
    float *dst = wav_dith + off;

    const uint64_t init_st = uint64_t(L) ^ 0x9E3779B97F4A7C15ULL;
    const int n_pairs = (L + 1) >> 1;
    const int stride = gridDim.x * blockDim.x;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pairs; p += stride) {
        const int i0 = p << 1;
        const int i1 = i0 + 1;
        float v0 = (i0 < n_raw) ? __ldg(&src[i0]) : 0.0f;
        if (!isfinite(v0)) v0 = 0.0f;
        float v1 = (i1 < n_raw) ? __ldg(&src[i1]) : 0.0f;
        if (!isfinite(v1)) v1 = 0.0f;
        if (dither > 0.0f) {
            const uint64_t st1 = init_st + uint64_t(2 * p + 1) * 0x9E3779B97F4A7C15ULL;
            const uint64_t st2 = init_st + uint64_t(2 * p + 2) * 0x9E3779B97F4A7C15ULL;
            const double u1 = fmax(splitmix64_u01_dev(st1), 1e-15);
            const double u2 = splitmix64_u01_dev(st2);
            const double r = sqrt(-2.0 * log(u1));
            const double th = 6.28318530717958647692 * u2;
            v0 += dither * float(r * cos(th));
            if (i1 < L) v1 += dither * float(r * sin(th));
        }
        dst[i0] = v0;
        if (i1 < L) dst[i1] = v1;
    }
}

/**
 * Exact 9-stage radix-2 float FFT-512 with on-the-fly preemphasis 0.97 + centered 400-sample window
 * (`grid = total_frames`, `block = 256`). Uses precomputed CPU twiddles for bit-exact FFT parity.
 */
__global__ void cohere_stft_fft512_batch_kernel(
    const float *__restrict__ wav_dith,       // packed by wav_off[b]
    const int32_t *__restrict__ wav_off,      // [B_enc]
    const int32_t *__restrict__ wav_pad_len,  // [B_enc]
    const int32_t *__restrict__ frame_clip,   // [total_frames]
    const int32_t *__restrict__ frame_local_t,// [total_frames]
    const float *__restrict__ win512,         // [512]
    const float *__restrict__ tw_r,           // [512]
    const float *__restrict__ tw_i,           // [512]
    float *__restrict__ pwr_out,              // [total_frames, 257]
    int total_frames
) {
    const int g = blockIdx.x;
    if (g >= total_frames) return;
    const int b = __ldg(&frame_clip[g]);
    const int t = __ldg(&frame_local_t[g]);
    const int L = __ldg(&wav_pad_len[b]);
    const float *x = wav_dith + __ldg(&wav_off[b]);

    __shared__ float sr[512];
    __shared__ float si[512];

    const int tid = threadIdx.x; // 0..255
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int idx = tid + k * 256; // 0..511
        const int s = t * kHopLen + idx - 256;
        float val = 0.0f;
        if (s >= 0 && s < L) {
            float xs = __ldg(&x[s]);
            if (s > 0) xs -= kPreemphasis * __ldg(&x[s - 1]);
            val = xs * __ldg(&win512[idx]);
        }
        const unsigned int rev = __brev(unsigned(idx)) >> 23;
        sr[rev] = val;
        si[rev] = 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < 9; ++stage) {
        const int half = 1 << stage;
        const int len = half << 1;
        const int grp = tid >> stage;
        const int j = tid & (half - 1);
        const int u = grp * len + j;
        const int v = u + half;

        const float wr = __ldg(&tw_r[half + j]);
        const float wi = __ldg(&tw_i[half + j]);
        const float ru = sr[u], iu = si[u];
        const float rv = sr[v], iv = si[v];
        const float vr = rv * wr - iv * wi;
        const float vi = rv * wi + iv * wr;
        sr[u] = ru + vr;
        si[u] = iu + vi;
        sr[v] = ru - vr;
        si[v] = iu - vi;
        __syncthreads();
    }

    float *prow = pwr_out + int64_t(g) * kFftBins;
    prow[tid] = sr[tid] * sr[tid] + si[tid] * si[tid];
    if (tid == 0) {
        prow[256] = sr[256] * sr[256] + si[256] * si[256];
    }
}

__device__ __forceinline__ double warp_sum32_f64_coh(double v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

/**
 * Per-(mel_bin, clip) log(max(x, 0) + 2^-24) + FP64 ddof=1 normalization strictly over valid frames t < T_b,
 * outputting dense [B_enc, T_stride, 128] FP16 with exact 0.0h tail padding (`grid = dim3(128, B_enc)`, `block = 256`).
 */
__global__ void cohere_mel_log_norm_batch_kernel(
    float *__restrict__ mel_f32_cat,           // [total_frames, 128] (mutated in-place to log-mel)
    const int32_t *__restrict__ mel_frame_off, // [B_enc]
    const int32_t *__restrict__ mel_nframes,   // [B_enc]
    half *__restrict__ mel_f16_out,            // [B_enc, T_stride, 128]
    int B_enc,
    int T_stride
) {
    const int m = blockIdx.x;
    const int b = blockIdx.y;
    if (m >= kMelBins || b >= B_enc) return;

    const int T = __ldg(&mel_nframes[b]);
    const int foff = __ldg(&mel_frame_off[b]);
    float *src = mel_f32_cat + int64_t(foff) * kMelBins;
    half *dst = mel_f16_out + int64_t(b) * int64_t(T_stride) * kMelBins;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    __shared__ double sm_d[8];

    // Pass 1: log + FP64 sum over t < T
    double lsum = 0.0;
    for (int t = tid; t < T; t += blockDim.x) {
        const float raw = src[int64_t(t) * kMelBins + m];
        const float lv = logf(fmaxf(raw, 0.0f) + kLogZeroGuard);
        src[int64_t(t) * kMelBins + m] = lv;
        lsum += double(lv);
    }
    lsum = warp_sum32_f64_coh(lsum);
    if (lane == 0) sm_d[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
        double g = 0.0;
        for (int i = 0; i < n_warps; ++i) g += sm_d[i];
        sm_d[0] = (T > 0) ? (g / double(T)) : 0.0;
    }
    __syncthreads();
    const double mean = sm_d[0];
    __syncthreads(); // Ensure all warps finish reading sm_d[0] before Pass 2 reuses sm_d[warp]

    // Pass 2: FP64 variance (ddof = 1) strictly over t < T
    double lvar = 0.0;
    if (T > 1) {
        for (int t = tid; t < T; t += blockDim.x) {
            const double d = double(src[int64_t(t) * kMelBins + m]) - mean;
            lvar += d * d;
        }
    }
    lvar = warp_sum32_f64_coh(lvar);
    if (lane == 0) sm_d[warp] = lvar;
    __syncthreads();
    if (tid == 0) {
        double gv = 0.0;
        for (int i = 0; i < n_warps; ++i) gv += sm_d[i];
        const double std_v = (T > 1) ? sqrt(gv / double(T - 1)) : 0.0;
        sm_d[0] = 1.0 / (std_v + double(kMelNormEps));
    }
    __syncthreads();
    const double inv = sm_d[0];

    // Pass 3: normalize valid frames + strict 0.0h tail
    for (int t = tid; t < T_stride; t += blockDim.x) {
        if (t < T) {
            const float v = float((double(src[int64_t(t) * kMelBins + m]) - mean) * inv);
            dst[int64_t(t) * kMelBins + m] = __float2half(v);
        } else {
            dst[int64_t(t) * kMelBins + m] = __float2half(0.0f);
        }
    }
}

} // namespace cuckoo_cohere
