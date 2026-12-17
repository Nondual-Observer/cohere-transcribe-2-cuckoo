/*
 * cohere_arch.hpp - Shared constants, geometry invariants, and CUDA error helpers for Cohere Transcribe 2.0 Cuckoo
 * ================================================================================================================
 * Supports both Cohere Transcribe 2.0 (2.15B: 48L enc_hd=160, 8L dec_hd=128)
 * and Cohere Transcribe 2.0 Nano (456M: 24L enc_hd=96, 4L dec_hd=128).
 */
#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace cuckoo_cohere {

static constexpr int kSampleRate = 16000;
static constexpr int kNfft = 512;
static constexpr int kWinLen = 400;
static constexpr int kHopLen = 160;
static constexpr int kMelBins = 128;
static constexpr int kFftBins = 257;
static constexpr float kDefaultDither = 1e-5f;
static constexpr float kPreemphasis = 0.97f;
static constexpr float kLogZeroGuard = 5.960464477539063e-8f; // 2^-24
static constexpr float kMelNormEps = 1e-5f;
static constexpr int kMaxMelFrames = 3600; // >35s @ 100fps
static constexpr int kMaxEncFrames = 512;  // 3600 / 8 = 450 <= 512
static constexpr int kMaxDecLen = 540;     // 6 prompt + 512 gen + margin

// Subsampler geometry (shared by 2.15B and Nano)
static constexpr int kSubChannels = 256;
static constexpr int kSubOutDim = 4096; // 256 * 16
static constexpr int kConformerDwKernel = 9;
static constexpr int kConformerDwPad = 4;

// Decoder geometry (shared by 2.15B and Nano)
static constexpr int kDecHidden = 1024;
static constexpr int kDecHeads = 8;
static constexpr int kDecKvHeads = 4;
static constexpr int kDecHeadDim = 128;

// Conservative anti-loop guard thresholds (period 1..8)
static constexpr int kLoopMaxPeriod = 8;
static constexpr int kLoopNeedP1 = 12;
static constexpr int kLoopNeedP2 = 10;
static constexpr int kLoopNeedP3 = 6;

static inline void set_err(char *buf, size_t sz, const std::string &msg) {
    if (!buf || sz == 0) return;
    size_t n = std::min(sz - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

struct StreamSyncOnExit {
    cudaStream_t s = nullptr;
    bool disarm = false;
    ~StreamSyncOnExit() {
        if (!disarm && s != nullptr) cudaStreamSynchronize(s);
    }
};

#define CHECK_CUDA(call, err)                                                               \
    do {                                                                                    \
        cudaError_t _e = (call);                                                            \
        if (_e != cudaSuccess) {                                                            \
            (err) = std::string(#call " failed: ") + cudaGetErrorString(_e);                \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

#define CHECK_CUBLAS(call, err)                                                             \
    do {                                                                                    \
        cublasStatus_t _s = (call);                                                         \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                  \
            (err) = std::string(#call " failed: cublasStatus=") + std::to_string(int(_s));  \
            return false;                                                                   \
        }                                                                                   \
    } while (0)

} // namespace cuckoo_cohere
