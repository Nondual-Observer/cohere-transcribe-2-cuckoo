#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuckoo_cohere_mlx.py
================================================================================
Autonomous Apple Silicon (MLX / Metal) runtime for `cohere_transcribe_2_cuckoo.sph`
(CohereLabs/cohere-transcribe-2.0, 2.15B -> ~1.16 GB single 4-bit file).

Zero external HuggingFace weights, transformers, tokenizers, or scipy needed at
runtime: loads quantized S63/FWHT-64 tensors, folded Conformer depthwise convs,
mel filterbank, Hann window, and SentencePiece vocab directly from `.sph`.
================================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

SPH3_MAGIC = b"SPH3V30\0"
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
PREEMPHASIS = 0.97
LOG_ZERO_GUARD = 2.0 ** -24
NORM_EPS = 1e-5

SUPPORTED_LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")

# Zero-Unpack Metal SIMD kernels (reused verbatim from Whisper Cuckoo v1.3.1; K_DIM % 256 == 0)
_METAL_U4_M1_K256_SRC = """
    uint lane = thread_position_in_threadgroup.x;
    uint sy = thread_position_in_threadgroup.y;
    uint row = threadgroup_position_in_grid.x * 8u + sy;

    if (row < n_rows) {
        device const uint* w_row = w_u32 + (uint64_t)row * (K_DIM >> 3);
        device const half* g_row = gam + (uint64_t)row * (K_DIM >> 6);
        float acc = 0.0f;
        uint n_tiles = K_DIM >> 8;
        for (uint t = 0; t < n_tiles; ++t) {
            uint w = w_row[(t << 5) + lane];
            float sc = float(g_row[(t << 2) + (lane >> 3)]);
            uint xb = (t << 8) + (lane << 3);
            half4 x0 = *(device const half4*)(x_in + xb + 0);
            half4 x1 = *(device const half4*)(x_in + xb + 4);
            float p = 0.0f;
            p = fma(LUT[w & 15u], float(x0.x), p);
            p = fma(LUT[(w >> 4) & 15u], float(x0.y), p);
            p = fma(LUT[(w >> 8) & 15u], float(x0.z), p);
            p = fma(LUT[(w >> 12) & 15u], float(x0.w), p);
            p = fma(LUT[(w >> 16) & 15u], float(x1.x), p);
            p = fma(LUT[(w >> 20) & 15u], float(x1.y), p);
            p = fma(LUT[(w >> 24) & 15u], float(x1.z), p);
            p = fma(LUT[(w >> 28) & 15u], float(x1.w), p);
            acc = fma(p, sc, acc);
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            y_out[row] = half(v);
        }
    }
"""

_METAL_I8_M1_K256_SRC = """
    uint lane = thread_position_in_threadgroup.x;
    uint sy = thread_position_in_threadgroup.y;
    uint row = threadgroup_position_in_grid.x * 8u + sy;

    if (row < n_rows) {
        device const char4* w_row = (device const char4*)(w_i8 + (uint64_t)row * K_DIM);
        device const half* g_row = gam + (uint64_t)row * (K_DIM >> 6);
        float acc = 0.0f;
        uint n_tiles = K_DIM >> 8;
        for (uint t = 0; t < n_tiles; ++t) {
            uint w_off = (t << 6) + (lane << 1);
            char4 w0 = w_row[w_off + 0];
            char4 w1 = w_row[w_off + 1];
            float sc = float(g_row[(t << 2) + (lane >> 3)]) * (1.0f / 127.0f);
            uint xb = (t << 8) + (lane << 3);
            half4 x0 = *(device const half4*)(x_in + xb + 0);
            half4 x1 = *(device const half4*)(x_in + xb + 4);
            float p = 0.0f;
            p = fma(float(w0.x), float(x0.x), p);
            p = fma(float(w0.y), float(x0.y), p);
            p = fma(float(w0.z), float(x0.z), p);
            p = fma(float(w0.w), float(x0.w), p);
            p = fma(float(w1.x), float(x1.x), p);
            p = fma(float(w1.y), float(x1.y), p);
            p = fma(float(w1.z), float(x1.z), p);
            p = fma(float(w1.w), float(x1.w), p);
            acc = fma(p, sc, acc);
        }
        float v = simd_sum(acc);
        if (lane == 0u) {
            y_out[row] = half(v);
        }
    }
"""

_METAL_U4_GEMM_K64_SRC = """
    uint tid_x = thread_position_in_threadgroup.x;
    uint sg_id = thread_position_in_threadgroup.y;
    uint tid = sg_id * 32u + tid_x;

    uint m0 = threadgroup_position_in_grid.y * 64u;
    uint n0 = threadgroup_position_in_grid.x * 64u;

    threadgroup union {
        struct {
            half Xs[64][40];
            half Ws[64][40];
        } tiles;
        float OutF[32][64];
    } smem;

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_ktiles = K_DIM >> 5;
    uint w_stride = K_DIM >> 3;
    uint g_stride = K_DIM >> 6;

    uint xr0 = tid >> 3;
    uint xc0 = (tid & 7u) << 2;
    uint wr  = tid >> 2;
    uint wc4 = tid & 3u;
    uint wk  = wc4 << 3;
    uint gn_w = n0 + wr;
    bool valid_w = (gn_w < R_dim);

    for (uint kt = 0; kt < n_ktiles; ++kt) {
        uint k_base = kt << 5;

        uint gm0 = m0 + xr0;
        if (gm0 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = *(device const half4*)(x_in + (uint64_t)gm0 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = half4(0.0h);
        }
        uint gm1 = m0 + xr0 + 32u;
        if (gm1 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = *(device const half4*)(x_in + (uint64_t)gm1 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = half4(0.0h);
        }

        if (valid_w) {
            uint w = w_u32[(uint64_t)gn_w * w_stride + (kt << 2) + wc4];
            half sc = gam[(uint64_t)gn_w * g_stride + (kt >> 1)];
            half4 v0 = half4(LUT_H[w & 15u], LUT_H[(w >> 4) & 15u], LUT_H[(w >> 8) & 15u], LUT_H[(w >> 12) & 15u]) * sc;
            half4 v1 = half4(LUT_H[(w >> 16) & 15u], LUT_H[(w >> 20) & 15u], LUT_H[(w >> 24) & 15u], LUT_H[(w >> 28) & 15u]) * sc;
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = v0;
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = v1;
        } else {
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = half4(0.0h);
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &smem.tiles.Xs[sg_m + 0u][ks], 40);
            simdgroup_load(a1, &smem.tiles.Xs[sg_m + 8u][ks], 40);
            simdgroup_load(b0, &smem.tiles.Ws[sg_n + 0u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.tiles.Ws[sg_n + 8u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b2, &smem.tiles.Ws[sg_n + 16u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b3, &smem.tiles.Ws[sg_n + 24u][ks], 40, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint half_pass = 0; half_pass < 2u; ++half_pass) {
        if ((sg_id >> 2) == half_pass) {
            uint lm = (sg_id & 2u) * 8u;
            simdgroup_store(acc00, &smem.OutF[lm + 0u][sg_n + 0u], 64);
            simdgroup_store(acc01, &smem.OutF[lm + 0u][sg_n + 8u], 64);
            simdgroup_store(acc02, &smem.OutF[lm + 0u][sg_n + 16u], 64);
            simdgroup_store(acc03, &smem.OutF[lm + 0u][sg_n + 24u], 64);
            simdgroup_store(acc10, &smem.OutF[lm + 8u][sg_n + 0u], 64);
            simdgroup_store(acc11, &smem.OutF[lm + 8u][sg_n + 8u], 64);
            simdgroup_store(acc12, &smem.OutF[lm + 8u][sg_n + 16u], 64);
            simdgroup_store(acc13, &smem.OutF[lm + 8u][sg_n + 24u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m_off = m0 + half_pass * 32u;
        #pragma unroll
        for (uint it = 0; it < 8u; ++it) {
            uint idx = tid + it * 256u;
            uint rm = idx >> 6;
            uint rn = idx & 63u;
            uint gm = m_off + rm;
            uint gn = n0 + rn;
            if (gm < M_dim && gn < R_dim) {
                y_out[(uint64_t)gm * R_dim + gn] = half(smem.OutF[rm][rn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_METAL_I8_GEMM_K64_SRC = """
    uint tid_x = thread_position_in_threadgroup.x;
    uint sg_id = thread_position_in_threadgroup.y;
    uint tid = sg_id * 32u + tid_x;

    uint m0 = threadgroup_position_in_grid.y * 64u;
    uint n0 = threadgroup_position_in_grid.x * 64u;

    threadgroup union {
        struct {
            half Xs[64][40];
            half Ws[64][40];
        } tiles;
        float OutF[32][64];
    } smem;

    uint sg_m = (sg_id >> 1) * 16u;
    uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint n_ktiles = K_DIM >> 5;
    device const char4* w_c4 = (device const char4*)w_i8;
    uint c4_stride = K_DIM >> 2;
    uint g_stride = K_DIM >> 6;

    uint xr0 = tid >> 3;
    uint xc0 = (tid & 7u) << 2;
    uint wr  = tid >> 2;
    uint wc4 = tid & 3u;
    uint wk  = wc4 << 3;
    uint gn_w = n0 + wr;
    bool valid_w = (gn_w < R_dim);

    for (uint kt = 0; kt < n_ktiles; ++kt) {
        uint k_base = kt << 5;

        uint gm0 = m0 + xr0;
        if (gm0 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = *(device const half4*)(x_in + (uint64_t)gm0 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0][xc0]) = half4(0.0h);
        }
        uint gm1 = m0 + xr0 + 32u;
        if (gm1 < M_dim) {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = *(device const half4*)(x_in + (uint64_t)gm1 * K_DIM + k_base + xc0);
        } else {
            *(threadgroup half4*)(&smem.tiles.Xs[xr0 + 32u][xc0]) = half4(0.0h);
        }

        if (valid_w) {
            uint base_c4 = (uint64_t)gn_w * c4_stride + (kt << 3) + (wc4 << 1);
            char4 q0 = w_c4[base_c4 + 0u];
            char4 q1 = w_c4[base_c4 + 1u];
            half sc = half(float(gam[(uint64_t)gn_w * g_stride + (kt >> 1)]) * (1.0f / 127.0f));
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = half4(q0.x, q0.y, q0.z, q0.w) * sc;
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = half4(q1.x, q1.y, q1.z, q1.w) * sc;
        } else {
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 0u]) = half4(0.0h);
            *(threadgroup half4*)(&smem.tiles.Ws[wr][wk + 4u]) = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0; ks < 32u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_half8x8 b0, b1, b2, b3;
            simdgroup_load(a0, &smem.tiles.Xs[sg_m + 0u][ks], 40);
            simdgroup_load(a1, &smem.tiles.Xs[sg_m + 8u][ks], 40);
            simdgroup_load(b0, &smem.tiles.Ws[sg_n + 0u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &smem.tiles.Ws[sg_n + 8u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b2, &smem.tiles.Ws[sg_n + 16u][ks], 40, ulong2(0, 0), true);
            simdgroup_load(b3, &smem.tiles.Ws[sg_n + 24u][ks], 40, ulong2(0, 0), true);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint half_pass = 0; half_pass < 2u; ++half_pass) {
        if ((sg_id >> 2) == half_pass) {
            uint lm = (sg_id & 2u) * 8u;
            simdgroup_store(acc00, &smem.OutF[lm + 0u][sg_n + 0u], 64);
            simdgroup_store(acc01, &smem.OutF[lm + 0u][sg_n + 8u], 64);
            simdgroup_store(acc02, &smem.OutF[lm + 0u][sg_n + 16u], 64);
            simdgroup_store(acc03, &smem.OutF[lm + 0u][sg_n + 24u], 64);
            simdgroup_store(acc10, &smem.OutF[lm + 8u][sg_n + 0u], 64);
            simdgroup_store(acc11, &smem.OutF[lm + 8u][sg_n + 8u], 64);
            simdgroup_store(acc12, &smem.OutF[lm + 8u][sg_n + 16u], 64);
            simdgroup_store(acc13, &smem.OutF[lm + 8u][sg_n + 24u], 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint m_off = m0 + half_pass * 32u;
        #pragma unroll
        for (uint it = 0; it < 8u; ++it) {
            uint idx = tid + it * 256u;
            uint rm = idx >> 6;
            uint rn = idx & 63u;
            uint gm = m_off + rm;
            uint gn = n0 + rn;
            if (gm < M_dim && gn < R_dim) {
                y_out[(uint64_t)gm * R_dim + gn] = half(smem.OutF[rm][rn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def make_h64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


def _resample_1d_linear_sinc_np(pcm: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Zero-dependency polyphase/sinc resampler fallback when neither scipy nor ffmpeg is present."""
    osr = int(orig_sr)
    tsr = int(target_sr)
    if osr < 1000 or osr > 768000:
        raise ValueError(f"Unsupported sample rate {orig_sr} Hz (expected 1000..768000 Hz)")
    if osr == tsr or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    est_out = float(pcm.shape[0]) * float(tsr) / float(osr)
    if not math.isfinite(est_out) or est_out > float(1 << 29):
        raise ValueError("Resampled audio length exceeds maximum supported duration")
    try:
        from scipy.signal import resample_poly
        g = math.gcd(osr, tsr)
        return resample_poly(pcm, tsr // g, osr // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(est_out)))
        # Anti-alias low-pass in frequency domain when downsampling
        spec = np.fft.rfft(pcm.astype(np.float64))
        n_freq_out = n_out // 2 + 1
        spec_out = np.zeros(n_freq_out, dtype=np.complex128)
        k_copy = min(spec.shape[0], n_freq_out)
        spec_out[:k_copy] = spec[:k_copy]
        out = np.fft.irfft(spec_out, n=n_out) * (float(n_out) / float(pcm.shape[0]))
        return out.astype(np.float32)


def _read_riff_wav_any_np(path: Path) -> tuple[np.ndarray, int] | None:
    """Zero-dependency RIFF/WAVE reader supporting 16/24/32-bit PCM and 32/64-bit IEEE float."""
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    fmt_tag = channels = sr = bits = 0
    pcm_bytes: bytes | None = None
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8 : min(len(data), pos + 8 + csz)]
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", body, 0)
            if fmt_tag == 0xFFFE and len(body) >= 26:
                fmt_tag = struct.unpack_from("<H", body, 24)[0]
        elif cid == b"data":
            if pcm_bytes is None:
                pcm_bytes = body
        pos += 8 + csz + (csz & 1)
    if pcm_bytes is None:
        return None
    if channels <= 0 or channels > 64 or sr < 1000 or sr > 768000:
        raise ValueError(f"Unsupported WAV header: channels={channels}, sample_rate={sr} Hz (expected 1..64 ch, 1000..768000 Hz)")
    if fmt_tag == 1:  # PCM int
        if bits == 16:
            nb = (len(pcm_bytes) // 2) * 2
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<i2").astype(np.float32) / 32768.0
        elif bits == 24:
            n_samp = len(pcm_bytes) // 3
            b = np.frombuffer(pcm_bytes[: n_samp * 3], dtype=np.uint8).reshape(n_samp, 3)
            i32 = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
            i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
            arr = i32.astype(np.float32) / 8388608.0
        elif bits == 32:
            nb = (len(pcm_bytes) // 4) * 4
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<i4").astype(np.float32) / 2147483648.0
        elif bits == 8:
            arr = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
    elif fmt_tag == 3:  # IEEE float
        if bits == 32:
            nb = (len(pcm_bytes) // 4) * 4
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<f4").astype(np.float32, copy=True)
        elif bits == 64:
            nb = (len(pcm_bytes) // 8) * 8
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<f8").astype(np.float32)
        else:
            return None
    else:
        return None
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if channels > 1:
        n_frames = arr.shape[0] // channels
        arr = arr[: n_frames * channels].reshape(n_frames, channels).mean(axis=1)
    return arr, sr


def load_audio_mono_16k_np(audio: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(audio, np.ndarray):
        arr = np.nan_to_num(audio.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 2:
            arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
        return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)
    p = Path(audio)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.suffix.lower() == ".wav":
        parsed = _read_riff_wav_any_np(p)
        if parsed is not None:
            pcm, sr = parsed
            out = _resample_1d_linear_sinc_np(pcm, sr, SAMPLE_RATE)
            return np.ascontiguousarray(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"ffmpeg required to decode non-WAV audio {p}")
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-threads", "0", "-i", str(p), "-t", "14400", "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {p}: {proc.stderr.decode('utf-8', errors='replace')}")
    return np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0


def split_audio_cohere_energy(
    wav: np.ndarray,
    max_clip_s: float = 35.0,
    overlap_s: float = 5.0,
    min_energy_win: int = 1600,
) -> list[np.ndarray]:
    """Exact port of CohereAsrFeatureExtractor._split_audio_chunks_energy."""
    n = int(wav.shape[0])
    fast_thresh = max(0.0, max_clip_s - overlap_s)
    if n / float(SAMPLE_RATE) <= fast_thresh:
        return [wav]
    chunk_size = max(1, int(round(max_clip_s * SAMPLE_RATE)))
    ctx_size = max(1, int(round(overlap_s * SAMPLE_RATE)))
    if n <= chunk_size:
        return [wav]
    chunks: list[np.ndarray] = []
    idx = 0
    while idx < n:
        if idx + chunk_size >= n:
            chunks.append(wav[idx:n])
            break
        s0 = max(idx, idx + chunk_size - ctx_size)
        s1 = min(idx + chunk_size, n)
        seg = wav[s0:s1]
        if seg.shape[0] <= min_energy_win:
            split_pt = (s0 + s1) // 2
        else:
            upper = seg.shape[0] - min_energy_win
            best_e = float("inf")
            split_pt = s0
            for i in range(0, upper, min_energy_win):
                w = seg[i : i + min_energy_win]
                e = float(np.sqrt(np.mean(w * w)))
                if e < best_e:
                    best_e = e
                    split_pt = s0 + i
        split_pt = max(idx + 1, min(split_pt, n))
        chunks.append(wav[idx:split_pt])
        idx = split_pt
    return [c for c in chunks if c.shape[0] > 0]


class CohereSentencePieceDecoder:
    """Zero-dependency SentencePiece BPE decoder matching Cohere tokenizer.json."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.vocab: list[str] = payload["vocab"]
        self.special_ids: set[int] = set(int(x) for x in payload["special_ids"])
        self.tokens: dict[str, int] = {k: int(v) for k, v in payload["tokens"].items()}
        self.languages: dict[str, int] = {k: int(v) for k, v in payload["languages"].items()}

    def build_prompt(self, language: str | None = "en", mode: str = "verbatim", pnc: bool = True) -> list[int]:
        if mode not in ("clean", "verbatim"):
            raise ValueError(f"Unsupported mode {mode!r}; use 'clean' or 'verbatim'")
        t = self.tokens
        if language is None or language.strip().lower() in ("", "auto", "detect"):
            lang_id = t["unklang"]
        else:
            lc = language.strip().lower()
            if lc not in self.languages:
                raise ValueError(f"Unsupported language {language!r}; supported: {sorted(self.languages)} or 'auto'")
            lang_id = self.languages[lc]
        return [
            t["decoder_start"],
            t["startofcontext"],
            t["startoftranscript"],
            t["pnc"] if pnc else t["nopnc"],
            t[mode],
            lang_id,
        ]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        for tid in token_ids:
            if skip_special_tokens and tid in self.special_ids:
                continue
            if tid < 0 or tid >= len(self.vocab):
                continue
            piece = self.vocab[tid]
            if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                try:
                    buf.append(int(piece[3:5], 16))
                    continue
                except ValueError:
                    pass
            buf.extend(piece.replace("\u2581", " ").encode("utf-8"))
        text = buf.decode("utf-8", errors="replace")
        if text.startswith(" "):
            text = text[1:]
        return text


def _build_rope_tables(max_len: int, head_dim: int, theta: float) -> tuple[mx.array, mx.array]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    pos = np.arange(max_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return mx.array(np.cos(emb).astype(np.float16)), mx.array(np.sin(emb).astype(np.float16))


def _apply_rope_bhld(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    # x: [1, H, L, D], cos/sin: [L, D]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = mx.concatenate([-x2, x1], axis=-1)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    return x * c + rot * s


class CuckooCohereMLX:
    """Zero-unpack Apple Silicon MLX runtime for `cohere_transcribe_2_cuckoo.sph`."""

    def __init__(self, sph_path: str | Path) -> None:
        t0 = time.perf_counter()
        self._infer_lock = threading.Lock()
        self.sph_path = Path(sph_path)
        if not self.sph_path.is_file():
            raise FileNotFoundError(f"SPH3 file not found: {self.sph_path}")
        raw = self.sph_path.read_bytes()
        if len(raw) < 16 or raw[:8] != SPH3_MAGIC:
            raise ValueError(f"Invalid SPH3 magic in {self.sph_path}")
        ver, hdr_len = struct.unpack("<II", raw[8:16])
        if ver != 3:
            raise ValueError(f"Unsupported SPH3 version {ver}")
        if hdr_len == 0 or hdr_len > (64 << 20) or (16 + hdr_len) > len(raw):
            raise ValueError(f"Truncated or oversized SPH3 header in {self.sph_path}")
        self.header = json.loads(raw[16 : 16 + hdr_len].decode("utf-8"))
        if self.header.get("model_family") not in ("cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"):
            raise ValueError(f"Unexpected model_family: {self.header.get('model_family')!r}")
        self.arch = self.header["arch"]
        self.eps = float(self.arch["rms_norm_eps"])
        self.enc_ff_scale = float(self.arch["enc_ff_scale"])
        self.n_enc = int(self.arch["enc_layers"])
        self.n_dec = int(self.arch["dec_layers"])
        self.enc_h = int(self.arch["enc_hidden"])
        self.enc_heads = int(self.arch["enc_heads"])
        self.enc_hd = int(self.arch["enc_head_dim"])
        self.sub_ch = int(self.arch.get("enc_subsampling_channels", 256))
        self.max_clip_s = float(self.arch.get("max_audio_clip_s", 35.0))
        self.overlap_s = float(self.arch.get("overlap_chunk_second", 5.0))
        self.dec_h = int(self.arch["dec_hidden"])
        self.dec_heads = int(self.arch["dec_heads"])
        self.dec_kv_heads = int(self.arch["dec_kv_heads"])
        self.dec_hd = int(self.arch["dec_head_dim"])
        self.vocab_size = int(self.arch["vocab_size"])

        data_base = 16 + hdr_len
        mv = memoryview(raw)[data_base:]

        self.lut16 = self.header["lut16"]
        if len(self.lut16) != 16 or not all(math.isfinite(float(v)) for v in self.lut16):
            raise ValueError("SPH3 header lut16 must contain 16 finite floats")
        self.lut16_np = np.array(self.lut16, dtype=np.float32)
        self.h64_np = make_h64_np()
        self.h64_mx = mx.array(self.h64_np, dtype=mx.float16)

        # Compile Metal zero-unpack kernels for all distinct K_DIMs
        lut_hdr = "constant float LUT[16] = {" + ", ".join(f"{float(v):.7f}f" for v in self.lut16) + "};\n"
        lut_gemm_hdr = (
            "#include <metal_simdgroup_matrix>\n"
            "constant half LUT_H[16] = {" + ", ".join(f"half({float(v):.7f}f)" for v in self.lut16) + "};\n"
        )
        self._ku4_m1: dict[int, Any] = {}
        self._ki8_m1: dict[int, Any] = {}
        self._ku4_mm: dict[int, Any] = {}
        self._ki8_mm: dict[int, Any] = {}
        kdims = sorted({int(t["stored_shape"][1]) for t in self.header["toc"] if "stored_shape" in t})
        for kd in kdims:
            if kd <= 0 or (kd % 64) != 0:
                raise ValueError(f"Invalid quantized K_DIM={kd} (must be positive multiple of 64)")
            if (kd % 256) == 0:
                self._ku4_m1[kd] = mx.fast.metal_kernel(
                    name=f"coh_u4_m1_k{kd}",
                    input_names=["x_in", "w_u32", "gam", "n_rows"],
                    output_names=["y_out"],
                    header=lut_hdr,
                    source=_METAL_U4_M1_K256_SRC.replace("K_DIM", str(kd)),
                )
                self._ki8_m1[kd] = mx.fast.metal_kernel(
                    name=f"coh_i8_m1_k{kd}",
                    input_names=["x_in", "w_i8", "gam", "n_rows"],
                    output_names=["y_out"],
                    source=_METAL_I8_M1_K256_SRC.replace("K_DIM", str(kd)),
                )
            self._ku4_mm[kd] = mx.fast.metal_kernel(
                name=f"coh_u4_mm_k{kd}",
                input_names=["x_in", "w_u32", "gam", "M_dim", "R_dim"],
                output_names=["y_out"],
                header=lut_gemm_hdr,
                source=_METAL_U4_GEMM_K64_SRC.replace("K_DIM", str(kd)),
            )
            self._ki8_mm[kd] = mx.fast.metal_kernel(
                name=f"coh_i8_mm_k{kd}",
                input_names=["x_in", "w_i8", "gam", "M_dim", "R_dim"],
                output_names=["y_out"],
                header="#include <metal_simdgroup_matrix>\n",
                source=_METAL_I8_GEMM_K64_SRC.replace("K_DIM", str(kd)),
            )

        # Load TOC
        self.q_tensors: dict[str, tuple[str, int, int, mx.array, mx.array]] = {}
        self.r_tensors: dict[str, mx.array] = {}
        self._embed_raw_np: dict[str, np.ndarray] = {}

        data_len = len(mv)

        def _slice(off: int, ln: int, label: str) -> memoryview:
            if off < 0 or ln < 0 or off + ln > data_len:
                raise ValueError(f"Out-of-bounds SPH3 tensor slice for {label} ({off}+{ln} > {data_len})")
            return mv[off : off + ln]

        for item in self.header["toc"]:
            name = item["name"]
            fmt = item["fmt"]
            if fmt == "sph3_u4_fp16":
                R, C = int(item["stored_shape"][0]), int(item["stored_shape"][1])
                w_np = np.frombuffer(_slice(int(item["off_w"]), int(item["len_w"]), name), dtype=np.uint32).reshape(R, C // 8).copy()
                s_np = np.frombuffer(_slice(int(item["off_sc"]), int(item["len_sc"]), name), dtype=np.float16).reshape(R, C // 64).copy()
                self.q_tensors[name] = ("u4", R, C, mx.array(w_np), mx.array(s_np))
                if name == "dec.embed_tokens":
                    self._embed_raw_np = {"fmt": "u4", "w": w_np, "s": s_np}
            elif fmt == "sph3_i8_fp16":
                R, C = int(item["stored_shape"][0]), int(item["stored_shape"][1])
                w_np = np.frombuffer(_slice(int(item["off_w"]), int(item["len_w"]), name), dtype=np.int8).reshape(R, C).copy()
                s_np = np.frombuffer(_slice(int(item["off_sc"]), int(item["len_sc"]), name), dtype=np.float16).reshape(R, C // 64).copy()
                self.q_tensors[name] = ("i8", R, C, mx.array(w_np), mx.array(s_np))
                if name == "dec.embed_tokens":
                    self._embed_raw_np = {"fmt": "i8", "w": w_np, "s": s_np}
            elif name == "cohere_vocab_json":
                vbytes = bytes(_slice(int(item["offset"]), int(item["nbytes"]), name))
                self.tokenizer = CohereSentencePieceDecoder(json.loads(vbytes.decode("utf-8")))
            elif fmt == "raw_fp16":
                arr = np.frombuffer(_slice(int(item["offset"]), int(item["nbytes"]), name), dtype=np.float16).reshape(item["shape"]).copy()
                if name.startswith("enc.pre.conv.") and name.endswith(".w"):
                    # PyTorch OIHW -> MLX OHWI
                    arr = np.ascontiguousarray(arr.transpose(0, 2, 3, 1))
                elif name.endswith(".conv.dw.w"):
                    # [1280, 9] -> MLX depthwise conv1d [1280, 9, 1]
                    arr = np.ascontiguousarray(arr.reshape(arr.shape[0], arr.shape[1], 1))
                self.r_tensors[name] = mx.array(arr, dtype=mx.float16)
            elif fmt == "raw_fp32":
                arr = np.frombuffer(_slice(int(item["offset"]), int(item["nbytes"]), name), dtype=np.float32).reshape(item["shape"]).copy()
                if name == "featurizer.fb":
                    self.mel_fb_np = arr  # [128, 257]
                elif name == "featurizer.window":
                    self.win_np = arr  # [400]
                else:
                    self.r_tensors[name] = mx.array(arr, dtype=mx.float16)

        # Precompute centered 512-sample Hann window for torch.stft(n_fft=512, win_length=400) parity
        pad_l = (N_FFT - WIN_LENGTH) // 2
        self.win512_np = np.zeros(N_FFT, dtype=np.float32)
        self.win512_np[pad_l : pad_l + WIN_LENGTH] = self.win_np

        # Precompute RoPE tables (enc up to 2048 frames = 163s, dec up to 1024 tokens)
        self.enc_cos, self.enc_sin = _build_rope_tables(2048, self.enc_hd, float(self.arch["enc_rope_theta"]))
        self.dec_cos, self.dec_sin = _build_rope_tables(1024, self.dec_hd, float(self.arch["dec_rope_theta"]))

        mx.eval(self.h64_mx, self.enc_cos, self.enc_sin, self.dec_cos, self.dec_sin)
        self.load_s = time.perf_counter() - t0

    def _fwht64(self, x: mx.array) -> mx.array:
        M, K = x.shape
        return (x.reshape(-1, 64) @ self.h64_mx).reshape(M, K)

    def _lin_rot(self, xr: mx.array, name: str, bias_name: str | None = None) -> mx.array:
        fmt, R, C, w, sc = self.q_tensors[name]
        M = xr.shape[0]
        if M == 1 and C in self._ku4_m1:
            if fmt == "u4":
                y = self._ku4_m1[C](
                    inputs=[xr, w, sc, mx.array(R, dtype=mx.uint32)],
                    grid=(((R + 7) // 8) * 32, 8, 1),
                    threadgroup=(32, 8, 1),
                    output_shapes=[(1, R)],
                    output_dtypes=[mx.float16],
                )[0]
            else:
                y = self._ki8_m1[C](
                    inputs=[xr, w, sc, mx.array(R, dtype=mx.uint32)],
                    grid=(((R + 7) // 8) * 32, 8, 1),
                    threadgroup=(32, 8, 1),
                    output_shapes=[(1, R)],
                    output_dtypes=[mx.float16],
                )[0]
        else:
            gx = ((R + 63) // 64) * 32
            gy = ((M + 63) // 64) * 8
            if fmt == "u4":
                y = self._ku4_mm[C](
                    inputs=[xr, w, sc, mx.array(M, dtype=mx.uint32), mx.array(R, dtype=mx.uint32)],
                    grid=(gx, gy, 1),
                    threadgroup=(32, 8, 1),
                    output_shapes=[(M, R)],
                    output_dtypes=[mx.float16],
                )[0]
            else:
                y = self._ki8_mm[C](
                    inputs=[xr, w, sc, mx.array(M, dtype=mx.uint32), mx.array(R, dtype=mx.uint32)],
                    grid=(gx, gy, 1),
                    threadgroup=(32, 8, 1),
                    output_shapes=[(M, R)],
                    output_dtypes=[mx.float16],
                )[0]
        if bias_name is not None:
            y = y + self.r_tensors[bias_name]
        return y

    def _lin(self, x: mx.array, name: str, bias_name: str | None = None) -> mx.array:
        return self._lin_rot(self._fwht64(x), name, bias_name)

    def _embed_lookup(self, token_ids: list[int]) -> mx.array:
        if "dec.embed_tokens" in self.r_tensors:
            return self.r_tensors["dec.embed_tokens"][mx.array(token_ids, dtype=mx.int32)]
        info = self._embed_raw_np
        fmt = info["fmt"]
        n_groups = self.dec_h // 64
        rows = []
        for tid in token_ids:
            if tid < 0 or tid >= self.vocab_size:
                rows.append(np.zeros(self.dec_h, dtype=np.float32))
                continue
            sc = info["s"][tid].astype(np.float32)  # [n_groups]
            if fmt == "i8":
                w_rot = info["w"][tid].astype(np.float32).reshape(n_groups, 64) * (sc[:, None] / 127.0)
            else:
                u = info["w"][tid]
                vals = np.empty(self.dec_h, dtype=np.float32)
                for b in range(8):
                    vals[b::8] = self.lut16_np[(u >> (b * 4)) & 0xF]
                w_rot = vals.reshape(n_groups, 64) * sc[:, None]
            # Inverse FWHT-64 (H64 is symmetric & orthogonal: H64^T = H64!)
            w_orig = (w_rot @ self.h64_np).reshape(self.dec_h)
            rows.append(w_orig)
        return mx.array(np.stack(rows, axis=0).astype(np.float16), dtype=mx.float16)

    def extract_mel_np(self, wav: np.ndarray, dither: float = 1e-5) -> np.ndarray:
        """Exact CohereAsrFeatureExtractor log-mel spectrogram [T, 128] float32."""
        x = np.nan_to_num(wav.astype(np.float32, copy=True).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        L = x.shape[0]
        if L < 160:
            x = np.pad(x, (0, 160 - L))
            L = x.shape[0]
        if dither > 0.0:
            rng = np.random.default_rng(L)
            x += float(dither) * rng.standard_normal(L).astype(np.float32)
        # Preemphasis 0.97
        if L > 1:
            x[1:] = x[1:] - PREEMPHASIS * x[:-1]
        # STFT: center=True, pad_mode='constant' (256 zeros left & right), n_fft=512, hop=160
        pad = N_FFT // 2
        xp = np.pad(x, (pad, pad), mode="constant")
        n_frames_stft = (xp.shape[0] - N_FFT) // HOP_LENGTH + 1
        # Valid frame count per CohereAsrFeatureExtractor line 352: floor((L + 512 - 512) / 160)
        T = max(1, min(n_frames_stft, L // HOP_LENGTH))
        frames = np.lib.stride_tricks.as_strided(
            xp,
            shape=(T, N_FFT),
            strides=(xp.strides[0] * HOP_LENGTH, xp.strides[0]),
        )
        spec = np.fft.rfft(frames * self.win512_np[None, :], axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)  # [T, 257]
        mel = np.log(power @ self.mel_fb_np.T + LOG_ZERO_GUARD).astype(np.float32)  # [T, 128]
        # Per-feature normalization with unbiased std (ddof=1), matching line 362!
        mean = mel.mean(axis=0, keepdims=True)
        if T > 1:
            var = ((mel - mean) ** 2).sum(axis=0, keepdims=True) / float(T - 1)
            std = np.sqrt(var)
        else:
            std = np.zeros_like(mean)
        mel = (mel - mean) / (std + NORM_EPS)
        return np.ascontiguousarray(mel, dtype=np.float32)

    def encode(self, mel_np: np.ndarray) -> mx.array:
        # Subsampler Conv2d (NHWC): [1, T, 128, 1]
        h = mx.array(mel_np.astype(np.float16))[None, :, :, None]
        h = nn.silu(mx.conv2d(h, self.r_tensors["enc.pre.conv.0.w"], stride=2, padding=1) + self.r_tensors["enc.pre.conv.0.b"])
        h = mx.conv2d(h, self.r_tensors["enc.pre.conv.2.w"], stride=2, padding=1, groups=self.sub_ch) + self.r_tensors["enc.pre.conv.2.b"]
        h = nn.silu(mx.conv2d(h, self.r_tensors["enc.pre.conv.3.w"], stride=1, padding=0) + self.r_tensors["enc.pre.conv.3.b"])
        h = mx.conv2d(h, self.r_tensors["enc.pre.conv.5.w"], stride=2, padding=1, groups=self.sub_ch) + self.r_tensors["enc.pre.conv.5.b"]
        h = nn.silu(mx.conv2d(h, self.r_tensors["enc.pre.conv.6.w"], stride=1, padding=0) + self.r_tensors["enc.pre.conv.6.b"])
        # NHWC (1, T3, F=16, C=256) -> PyTorch (1, T3, C=256, F=16) -> (T3, 4096)
        T3 = h.shape[1]
        h = h.transpose(0, 1, 3, 2).reshape(T3, -1)
        x = self._lin(h, "enc.pre.out.w", "enc.pre.out.b")

        if T3 > self.enc_cos.shape[0]:
            self.enc_cos, self.enc_sin = _build_rope_tables(T3 + 256, self.enc_hd, float(self.arch["enc_rope_theta"]))
            mx.eval(self.enc_cos, self.enc_sin)
        cos = self.enc_cos[:T3]
        sin = self.enc_sin[:T3]
        scale = 1.0 / math.sqrt(self.enc_hd)
        ff_s = mx.array(self.enc_ff_scale, dtype=mx.float16)

        for li in range(self.n_enc):
            # 1. Half-step FFN1
            u = mx.fast.rms_norm(x, self.r_tensors[f"enc.{li}.norm_ff1"], self.eps)
            ur = self._fwht64(u)
            g = nn.silu(self._lin_rot(ur, f"enc.{li}.ff1.gate_proj.w", f"enc.{li}.ff1.gate_proj.b"))
            up = self._lin_rot(ur, f"enc.{li}.ff1.up_proj.w", f"enc.{li}.ff1.up_proj.b")
            x = x + ff_s * self._lin(g * up, f"enc.{li}.ff1.down_proj.w", f"enc.{li}.ff1.down_proj.b")

            # 2. Bidirectional Self-Attention (QK RMSNorm + RoPE)
            u = mx.fast.rms_norm(x, self.r_tensors[f"enc.{li}.norm_attn"], self.eps)
            ur = self._fwht64(u)
            q = self._lin_rot(ur, f"enc.{li}.attn.q.w").reshape(1, T3, self.enc_heads, self.enc_hd)
            k = self._lin_rot(ur, f"enc.{li}.attn.k.w").reshape(1, T3, self.enc_heads, self.enc_hd)
            v = self._lin_rot(ur, f"enc.{li}.attn.v.w").reshape(1, T3, self.enc_heads, self.enc_hd)
            q = mx.fast.rms_norm(q, self.r_tensors[f"enc.{li}.q_norm"], self.eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, self.r_tensors[f"enc.{li}.k_norm"], self.eps).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            q = _apply_rope_bhld(q, cos, sin)
            k = _apply_rope_bhld(k, cos, sin)
            att = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            att = att.transpose(0, 2, 1, 3).reshape(T3, self.enc_h)
            x = x + self._lin(att, f"enc.{li}.attn.o.w", f"enc.{li}.attn.o.b")

            # 3. Conformer ConvModule (pw1 -> GLU -> folded depthwise Conv1d -> SiLU -> pw2)
            u = mx.fast.rms_norm(x, self.r_tensors[f"enc.{li}.norm_conv"], self.eps)
            pw = self._lin(u, f"enc.{li}.conv.pw1.w", f"enc.{li}.conv.pw1.b")
            glu = pw[:, : self.enc_h] * mx.sigmoid(pw[:, self.enc_h :])
            dw = mx.conv1d(glu[None, :, :], self.r_tensors[f"enc.{li}.conv.dw.w"], stride=1, padding=4, groups=self.enc_h)[0]
            dw = nn.silu(dw + self.r_tensors[f"enc.{li}.conv.dw.b"])
            x = x + self._lin(dw, f"enc.{li}.conv.pw2.w", f"enc.{li}.conv.pw2.b")

            # 4. Half-step FFN2
            u = mx.fast.rms_norm(x, self.r_tensors[f"enc.{li}.norm_ff2"], self.eps)
            ur = self._fwht64(u)
            g = nn.silu(self._lin_rot(ur, f"enc.{li}.ff2.gate_proj.w", f"enc.{li}.ff2.gate_proj.b"))
            up = self._lin_rot(ur, f"enc.{li}.ff2.up_proj.w", f"enc.{li}.ff2.up_proj.b")
            x = x + ff_s * self._lin(g * up, f"enc.{li}.ff2.down_proj.w", f"enc.{li}.ff2.down_proj.b")

            # Periodic eval keeps intermediate Metal graph tiny (zero memory bloat)
            if (li + 1) % 8 == 0:
                mx.eval(x)

        x = mx.fast.rms_norm(x, self.r_tensors["enc.final_norm"], self.eps)
        enc_proj = self._lin(x, "dec.encoder_bridge.w")
        mx.eval(enc_proj)
        return enc_proj

    def _prepare_cross_kv(self, enc_proj: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        T3 = enc_proj.shape[0]
        er = self._fwht64(enc_proj)
        cks, cvs = [], []
        for li in range(self.n_dec):
            ck = self._lin_rot(er, f"dec.{li}.ca.k.w").reshape(1, T3, self.dec_heads, self.dec_hd)
            ck = mx.fast.rms_norm(ck, self.r_tensors[f"dec.{li}.ca.k_norm"], self.eps).transpose(0, 2, 1, 3)
            cv = self._lin_rot(er, f"dec.{li}.ca.v.w").reshape(1, T3, self.dec_heads, self.dec_hd).transpose(0, 2, 1, 3)
            cks.append(ck)
            cvs.append(cv)
        mx.eval(*cks, *cvs)
        return cks, cvs

    def _decode_step(
        self,
        token_ids: list[int],
        pos_offset: int,
        sk_cache: list[mx.array | None],
        sv_cache: list[mx.array | None],
        cks: list[mx.array],
        cvs: list[mx.array],
    ) -> mx.array:
        x = self._embed_lookup(token_ids)
        L = x.shape[0]
        cos = self.dec_cos[pos_offset : pos_offset + L]
        sin = self.dec_sin[pos_offset : pos_offset + L]
        scale = 1.0 / math.sqrt(self.dec_hd)
        mask = "causal" if L > 1 else None

        for li in range(self.n_dec):
            # 1. Causal GQA Self-Attention (QK RMSNorm + RoPE)
            u = mx.fast.rms_norm(x, self.r_tensors[f"dec.{li}.self_norm"], self.eps)
            ur = self._fwht64(u)
            q = self._lin_rot(ur, f"dec.{li}.sa.q.w").reshape(1, L, self.dec_heads, self.dec_hd)
            k = self._lin_rot(ur, f"dec.{li}.sa.k.w").reshape(1, L, self.dec_kv_heads, self.dec_hd)
            v = self._lin_rot(ur, f"dec.{li}.sa.v.w").reshape(1, L, self.dec_kv_heads, self.dec_hd)
            q = mx.fast.rms_norm(q, self.r_tensors[f"dec.{li}.sa.q_norm"], self.eps).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, self.r_tensors[f"dec.{li}.sa.k_norm"], self.eps).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            q = _apply_rope_bhld(q, cos, sin)
            k = _apply_rope_bhld(k, cos, sin)
            if sk_cache[li] is None:
                sk_cache[li], sv_cache[li] = k, v
            else:
                sk_cache[li] = mx.concatenate([sk_cache[li], k], axis=2)
                sv_cache[li] = mx.concatenate([sv_cache[li], v], axis=2)
            att = mx.fast.scaled_dot_product_attention(q, sk_cache[li], sv_cache[li], scale=scale, mask=mask)
            att = att.transpose(0, 2, 1, 3).reshape(L, self.dec_h)
            x = x + self._lin(att, f"dec.{li}.sa.o.w")

            # 2. Cross-Attention (QK RMSNorm, no RoPE)
            u = mx.fast.rms_norm(x, self.r_tensors[f"dec.{li}.cross_norm"], self.eps)
            q = self._lin(u, f"dec.{li}.ca.q.w").reshape(1, L, self.dec_heads, self.dec_hd)
            q = mx.fast.rms_norm(q, self.r_tensors[f"dec.{li}.ca.q_norm"], self.eps).transpose(0, 2, 1, 3)
            catt = mx.fast.scaled_dot_product_attention(q, cks[li], cvs[li], scale=scale)
            catt = catt.transpose(0, 2, 1, 3).reshape(L, self.dec_h)
            x = x + self._lin(catt, f"dec.{li}.ca.o.w")

            # 3. SwiGLU FFN
            u = mx.fast.rms_norm(x, self.r_tensors[f"dec.{li}.ffn_norm"], self.eps)
            ur = self._fwht64(u)
            g = nn.silu(self._lin_rot(ur, f"dec.{li}.ffn.gate_proj.w"))
            up = self._lin_rot(ur, f"dec.{li}.ffn.up_proj.w")
            x = x + self._lin(g * up, f"dec.{li}.ffn.down_proj.w")

        last = mx.fast.rms_norm(x[-1:, :], self.r_tensors["dec.final_norm"], self.eps)
        if "dec.embed_tokens" in self.r_tensors:
            logits = last @ self.r_tensors["dec.embed_tokens"].T
        else:
            logits = self._lin(last, "dec.embed_tokens")
        return logits[0]

    def transcribe_chunk(
        self,
        wav: np.ndarray,
        language: str | None = "en",
        mode: str = "verbatim",
        pnc: bool = True,
        max_new_tokens: int = 512,
        dither: float = 1e-5,
        anti_loop: bool = True,
    ) -> dict[str, Any]:
        if int(max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if wav.size == 0:
            return {"text": "", "tokens": [], "enc_s": 0.0, "dec_s": 0.0, "total_s": 0.0, "audio_s": 0.0}
        with self._infer_lock:
            t0 = time.perf_counter()
            mel = self.extract_mel_np(wav, dither=dither)
            enc_proj = self.encode(mel)
            t_enc = time.perf_counter() - t0

            t1 = time.perf_counter()
            cks, cvs = self._prepare_cross_kv(enc_proj)
            prompt = self.tokenizer.build_prompt(language=language, mode=mode, pnc=pnc)
            eos_id = self.tokenizer.tokens["eos"]
            need_dec_len = len(prompt) + min(int(max_new_tokens), 2 * int(enc_proj.shape[0]) + 16) + 8
            if need_dec_len > int(self.dec_cos.shape[0]):
                self.dec_cos, self.dec_sin = _build_rope_tables(
                    need_dec_len + 128, self.dec_hd, float(self.arch["dec_rope_theta"])
                )
                mx.eval(self.dec_cos, self.dec_sin)
            sk_cache: list[mx.array | None] = [None] * self.n_dec
            sv_cache: list[mx.array | None] = [None] * self.n_dec

            logits = self._decode_step(prompt, 0, sk_cache, sv_cache, cks, cvs)
            nxt = int(mx.argmax(logits).item())
            pos = len(prompt)
            gen: list[int] = []
            # Dynamic speech-rate cap (25 tok/s + 16, bounded by RoPE cache) + online repetition loop guard
            rope_cap = max(1, int(self.dec_cos.shape[0]) - pos - 1)
            dyn_cap = min(int(max_new_tokens), 2 * int(enc_proj.shape[0]) + 16, rope_cap)
            while nxt != eos_id and len(gen) < dyn_cap:
                gen.append(nxt)
                loop_trim = 0
                if anti_loop:
                    gl = len(gen)
                    for p in range(1, 9):
                        need = 12 if p == 1 else (10 if p == 2 else 6)
                        if gl >= p * need:
                            pat = gen[gl - p : gl]
                            ok = True
                            for k in range(2, need + 1):
                                if gen[gl - k * p : gl - (k - 1) * p] != pat:
                                    ok = False
                                    break
                            if ok:
                                loop_trim = p * (need - 1)
                                break
                    if loop_trim > 0:
                        del gen[-loop_trim:]
                        break
                if len(gen) >= dyn_cap:
                    break
                logits = self._decode_step([nxt], pos, sk_cache, sv_cache, cks, cvs)
                nxt = int(mx.argmax(logits).item())
                pos += 1
            t_dec = time.perf_counter() - t1

            text = self.tokenizer.decode(gen, skip_special_tokens=True)
            return {
                "text": text,
                "tokens": gen,
                "enc_s": t_enc,
                "dec_s": t_dec,
                "total_s": t_enc + t_dec,
                "audio_s": len(wav) / float(SAMPLE_RATE),
            }

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "en",
        mode: str = "verbatim",
        pnc: bool = True,
        max_new_tokens: int = 512,
        dither: float = 1e-5,
        anti_loop: bool = True,
    ) -> dict[str, Any]:
        wav = load_audio_mono_16k_np(audio)
        chunks = split_audio_cohere_energy(wav, max_clip_s=self.max_clip_s, overlap_s=self.overlap_s)
        texts: list[str] = []
        enc_s = dec_s = 0.0
        tot_toks = 0
        for ch in chunks:
            r = self.transcribe_chunk(ch, language=language, mode=mode, pnc=pnc, max_new_tokens=max_new_tokens, dither=dither, anti_loop=anti_loop)
            if r["text"]:
                texts.append(r["text"])
            enc_s += r["enc_s"]
            dec_s += r["dec_s"]
            tot_toks += len(r["tokens"])
        audio_s = len(wav) / float(SAMPLE_RATE)
        tot_s = enc_s + dec_s
        sep = "" if (language or "").strip().lower() in ("ja", "zh") else " "
        return {
            "text": sep.join(texts).strip(),
            "audio_s": audio_s,
            "enc_s": enc_s,
            "dec_s": dec_s,
            "total_s": tot_s,
            "rtfx": audio_s / max(tot_s, 1e-9),
            "tokens": tot_toks,
            "chunks": len(chunks),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Cohere Transcribe 2.0 Cuckoo MLX CLI")
    ap.add_argument("--sph", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--mode", choices=["clean", "verbatim"], default="verbatim")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--dither", type=float, default=1e-5)
    ap.add_argument("--no-anti-loop", action="store_true")
    args = ap.parse_args()

    model = CuckooCohereMLX(args.sph)
    res = model.transcribe(args.audio, language=args.lang, mode=args.mode, max_new_tokens=args.max_tokens, dither=args.dither, anti_loop=(not args.no_anti_loop))
    print(f"[LOAD {model.load_s:.2f}s | ENC {res['enc_s']*1000:.1f}ms | DEC {res['dec_s']*1000:.1f}ms | {res['rtfx']:.1f}x RT]")
    print(res["text"])


if __name__ == "__main__":
    main()
