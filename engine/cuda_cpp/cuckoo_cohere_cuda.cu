/*
 * cuckoo_cohere_cuda.cu - Native C++17 / CUDA Runtime for Cohere Transcribe 2.0 Cuckoo (v1.1.0)
 * ==============================================================================================
 * Copyright (c) 2026 Igor M. Zhuk. Non-Commercial Research License (no patent license granted).
 * Supports both Cohere Transcribe 2.0 (2.15B, 48L/8L) and Nano (456M, 24L/4L).
 *
 * Modular translation unit layout (zero monolithic spaghetti):
 *   - cohere_arch.hpp    : Geometry constants, anti-loop config, CUDA error & stream sync guards
 *   - sph_json.hpp       : Minimal zero-dep RFC 8259 JSON parser (classic locale)
 *   - cohere_utf.hpp     : RFC 3629 UTF-8 sanitizer, CJK/Kana join, locale-invariant JSON emitter
 *   - cohere_vocab.hpp   : SentencePiece BPE decoder & prompt builder
 *   - cohere_split.hpp   : Byte-identical >35s energy-valley chunker
 *   - cohere_arena.hpp   : Contiguous GPU arenas & dynamic batched workspace layout
 *   - cohere_mel.cuh     : CPU reference & bit-identical GPU Mel (SplitMix64 + radix-2 FFT512 + FP64 ddof=1)
 *   - cohere_kernels.cuh : FWHT-64, Q4/Q8 GEMV, streamed masked Conv2d, Conformer dw9/SDPA, GQA Decoder
 *   - cohere_engine.cuh  : Unified B=1 & dynamic B=128..1024 batched GPU pipeline
 *   - cohere_weights.cuh : SPH3V30 container loader & GPU Mel/RoPE table precomputation
 *   - cohere_selftest.cuh: Full weight-free CUDA kernel parity suite (with c_lut16 save/restore)
 *   - cohere_c_api.inl   : Pure C ABI exports (cuckoo_cohere_cuda_create, transcribe_pcm[_batch]_json)
 */

#include "cuckoo_cohere_api.h"
#include "cohere_engine.cuh"
#include "cohere_weights.cuh"
#include "cohere_selftest.cuh"
#include "cohere_c_api.inl"
