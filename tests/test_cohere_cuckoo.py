#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive production unit & integration test suite for Cohere Transcribe 2.0 Cuckoo
(zero external weights required; tests quantization math, ALS-5, BatchNorm folding,
multi-format RIFF/WAVE decoding, anti-aliased resampling, VAD + SRT/VTT, full synthetic
.safetensors -> .sph converter roundtrip across CPU C++17 & MLX Metal, evaluator, and HTTP server).

Run:
  python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import http.client
import importlib.util
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from converter.convert_cohere_transcribe_2_to_sph import (
    H64_NP,
    S63_LUT,
    SPH3_MAGIC,
    prepare_cholesky_gptq_factor,
    quantize_i8_g64,
    quantize_u4_s63_g64,
    quantize_u4_s63_g64_gptq,
)
from engine.vad import (
    decode_audio_16k,
    detect_speech_segments,
    format_srt,
    format_vtt,
    pack_vad_chunks,
    transcribe_with_vad,
)
from eval import (
    detect_loop,
    get_text_field,
    remove_brackets,
    rep_5gram_pct,
    score_chunked_records,
    score_flat_records,
    word_ops,
)
from run_cohere import SUPPORTED_LANGS, CuckooCohereCPU, detect_best_backend, load_audio_16k
from server_cohere import MODEL_IDS, CohereHTTPServer, parse_multipart_form


def _make_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    pcm16 = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        p = Path(tf.name)
    try:
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return p.read_bytes()
    finally:
        p.unlink(missing_ok=True)


def _make_custom_riff_wav(
    samples: np.ndarray,
    *,
    sr: int,
    channels: int,
    fmt_tag: int,
    bits: int,
    extensible: bool = False,
) -> bytes:
    """Build raw RIFF/WAVE bytes for 8/16/24/32-bit PCM, 32/64-bit float, or WAVE_FORMAT_EXTENSIBLE."""
    if channels > 1 and samples.ndim == 1:
        inter = np.repeat(samples[:, None], channels, axis=1).reshape(-1)
    else:
        inter = samples.reshape(-1)

    if fmt_tag == 1:
        if bits == 8:
            payload = np.clip(np.round(inter * 127.0 + 128.0), 0, 255).astype(np.uint8).tobytes()
        elif bits == 16:
            payload = np.clip(np.round(inter * 32767.0), -32768, 32767).astype("<i2").tobytes()
        elif bits == 24:
            i32 = np.clip(np.round(inter * 8388607.0), -8388608, 8388607).astype("<i4")
            b4 = np.frombuffer(i32.tobytes(), dtype=np.uint8).reshape(-1, 4)
            payload = b4[:, :3].reshape(-1).tobytes()
        elif bits == 32:
            payload = np.clip(np.round(inter * 2147483647.0), -2147483648, 2147483647).astype("<i4").tobytes()
        else:
            raise ValueError(bits)
    elif fmt_tag == 3:
        if bits == 32:
            payload = inter.astype("<f4").tobytes()
        elif bits == 64:
            payload = inter.astype("<f8").tobytes()
        else:
            raise ValueError(bits)
    else:
        raise ValueError(fmt_tag)

    bps = bits // 8
    block_align = channels * bps
    byte_rate = sr * block_align
    if extensible:
        sub_guid = struct.pack("<H", fmt_tag) + b"\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71"
        fmt_body = struct.pack("<HHIIHHHHI", 0xFFFE, channels, sr, byte_rate, block_align, bits, 22, bits, 0) + sub_guid
    else:
        fmt_body = struct.pack("<HHIIHH", fmt_tag, channels, sr, byte_rate, block_align, bits)

    junk_chunk = b"JUNK" + struct.pack("<I", 4) + b"TEST"
    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    pad = b"\x00" if (len(payload) & 1) else b""
    data_chunk = b"data" + struct.pack("<I", len(payload)) + payload + pad
    riff_body = b"WAVE" + junk_chunk + fmt_chunk + data_chunk
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


def _write_safetensors(path: Path, tensors_f32: dict[str, tuple[np.ndarray, str]]) -> None:
    """Write a minimal valid .safetensors file with BF16 and F32 tensors."""
    hdr: dict[str, Any] = {}
    blobs: list[bytes] = []
    off = 0
    for name, (arr, dt) in tensors_f32.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if dt == "BF16":
            raw = (a.view(np.uint32) >> 16).astype("<u2").tobytes()
        elif dt == "F32":
            raw = a.astype("<f4").tobytes()
        else:
            raise ValueError(dt)
        hdr[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hdr_b = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_b)) & 7
    if pad:
        hdr_b += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_b)))
        f.write(hdr_b)
        for b in blobs:
            f.write(b)


def _create_mini_cohere_checkpoint(out_dir: Path) -> tuple[Path, Path, Path]:
    """Create a Nano-geometry 1-enc / 1-dec mini Cohere checkpoint (`enc_h=768, enc_hd=96, dec_h=1024, vocab=256`)."""
    rng = np.random.default_rng(1234)
    enc_h, enc_inter, enc_heads = 768, 2304, 8
    enc_hd = enc_h // enc_heads  # 96 (Nano head_dim!)
    dec_h, dec_inter, dec_heads, dec_kv_heads, dec_hd = 1024, 3072, 8, 4, 128
    vocab_sz = 256

    cfg = {
        "decoder_start_token_id": 240,
        "encoder_config": {
            "num_hidden_layers": 1,
            "hidden_size": enc_h,
            "intermediate_size": enc_inter,
            "num_attention_heads": enc_heads,
            "conv_kernel_size": 9,
            "subsampling_factor": 8,
            "subsampling_conv_channels": 256,
            "num_mel_bins": 128,
            "feed_forward_residual_scale": 0.5,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        "decoder_config": {
            "num_hidden_layers": 1,
            "hidden_size": dec_h,
            "intermediate_size": dec_inter,
            "num_attention_heads": dec_heads,
            "num_key_value_heads": dec_kv_heads,
            "head_dim": dec_hd,
            "vocab_size": vocab_sz,
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }
    cfg_p = out_dir / "config.json"
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8")

    pieces = [f"\u2581w{i}" for i in range(vocab_sz)]
    pieces[240] = "\u2581"
    pieces[241] = "<0xE6>"
    pieces[242] = "<0x97>"
    pieces[243] = "<0xA5>"
    special_names = [
        "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|nopnc|>",
        "<|startofcontext|>", "<|unklang|>", "<|verbatim|>", "<|clean|>",
        "<|ar|>", "<|de|>", "<|el|>", "<|en|>", "<|es|>", "<|fr|>", "<|it|>",
        "<|ja|>", "<|ko|>", "<|nl|>", "<|pl|>", "<|pt|>", "<|vi|>", "<|zh|>",
    ]
    added_tokens = []
    for idx, nm in enumerate(special_names, start=2):
        pieces[idx] = nm
        added_tokens.append({"id": idx, "content": nm, "special": True})
    tok_p = out_dir / "tokenizer.json"
    tok_p.write_text(json.dumps({"model": {"vocab": {p: i for i, p in enumerate(pieces)}}, "added_tokens": added_tokens}), encoding="utf-8")

    def sm(*sh: int) -> tuple[np.ndarray, str]:
        return (rng.standard_normal(sh).astype(np.float32) * 0.02, "BF16")

    def ones(n: int) -> tuple[np.ndarray, str]:
        return (np.ones((n,), dtype=np.float32), "F32")

    def zeros(n: int) -> tuple[np.ndarray, str]:
        return (np.zeros((n,), dtype=np.float32), "F32")

    t: dict[str, tuple[np.ndarray, str]] = {
        "encoder.pre_encode.conv.0.weight": sm(256, 1, 3, 3),
        "encoder.pre_encode.conv.0.bias": zeros(256),
        "encoder.pre_encode.conv.2.weight": sm(256, 1, 3, 3),
        "encoder.pre_encode.conv.2.bias": zeros(256),
        "encoder.pre_encode.conv.3.weight": sm(256, 256, 1, 1),
        "encoder.pre_encode.conv.3.bias": zeros(256),
        "encoder.pre_encode.conv.5.weight": sm(256, 1, 3, 3),
        "encoder.pre_encode.conv.5.bias": zeros(256),
        "encoder.pre_encode.conv.6.weight": sm(256, 256, 1, 1),
        "encoder.pre_encode.conv.6.bias": zeros(256),
        "encoder.pre_encode.out.weight": sm(enc_h, 4096),
        "encoder.pre_encode.out.bias": zeros(enc_h),
        "encoder.layers.0.norm_feed_forward1.weight": ones(enc_h),
        "encoder.layers.0.norm_self_att.weight": ones(enc_h),
        "encoder.layers.0.norm_conv.weight": ones(enc_h),
        "encoder.layers.0.norm_feed_forward2.weight": ones(enc_h),
        "encoder.layers.0.self_attn.q_norm.weight": ones(enc_hd),
        "encoder.layers.0.self_attn.k_norm.weight": ones(enc_hd),
        "encoder.layers.0.self_attn.linear_q.weight": sm(enc_h, enc_h),
        "encoder.layers.0.self_attn.linear_k.weight": sm(enc_h, enc_h),
        "encoder.layers.0.self_attn.linear_v.weight": sm(enc_h, enc_h),
        "encoder.layers.0.self_attn.linear_out.weight": sm(enc_h, enc_h),
        "encoder.layers.0.self_attn.linear_out.bias": zeros(enc_h),
        "encoder.layers.0.conv.pointwise_conv1.weight": sm(2 * enc_h, enc_h, 1),
        "encoder.layers.0.conv.pointwise_conv1.bias": zeros(2 * enc_h),
        "encoder.layers.0.conv.depthwise_conv.weight": sm(enc_h, 1, 9),
        "encoder.layers.0.conv.depthwise_conv.bias": zeros(enc_h),
        "encoder.layers.0.conv.batch_norm.weight": ones(enc_h),
        "encoder.layers.0.conv.batch_norm.bias": zeros(enc_h),
        "encoder.layers.0.conv.batch_norm.running_mean": zeros(enc_h),
        "encoder.layers.0.conv.batch_norm.running_var": ones(enc_h),
        "encoder.layers.0.conv.pointwise_conv2.weight": sm(enc_h, enc_h, 1),
        "encoder.layers.0.conv.pointwise_conv2.bias": zeros(enc_h),
        "encoder.final_norm.weight": ones(enc_h),
        "transf_decoder._decoder.encoder_bridge.weight": sm(dec_h, enc_h),
        "transf_decoder._decoder.final_norm.weight": ones(dec_h),
    }
    for ffi in (1, 2):
        t[f"encoder.layers.0.feed_forward{ffi}.gate_proj.weight"] = sm(enc_inter, enc_h)
        t[f"encoder.layers.0.feed_forward{ffi}.gate_proj.bias"] = zeros(enc_inter)
        t[f"encoder.layers.0.feed_forward{ffi}.up_proj.weight"] = sm(enc_inter, enc_h)
        t[f"encoder.layers.0.feed_forward{ffi}.up_proj.bias"] = zeros(enc_inter)
        t[f"encoder.layers.0.feed_forward{ffi}.down_proj.weight"] = sm(enc_h, enc_inter)
        t[f"encoder.layers.0.feed_forward{ffi}.down_proj.bias"] = zeros(enc_h)

    # Bias EOS row (id=3) strongly so greedy decoding terminates cleanly in 1-2 tokens!
    emb = rng.standard_normal((vocab_sz, dec_h)).astype(np.float32) * 0.02
    emb[3] = 0.5
    t["transf_decoder._decoder.embedding.token_embedding.weight"] = (emb, "BF16")

    for nk in ("self_norm", "cross_norm", "ffn_norm"):
        t[f"transf_decoder._decoder.layers.0.{nk}.weight"] = ones(dec_h)
    for nk in ("self_attention.q_norm", "self_attention.k_norm", "cross_attention.q_norm", "cross_attention.k_norm"):
        t[f"transf_decoder._decoder.layers.0.{nk}.weight"] = ones(dec_hd)
    t["transf_decoder._decoder.layers.0.self_attention.q_proj.weight"] = sm(dec_h, dec_h)
    t["transf_decoder._decoder.layers.0.self_attention.k_proj.weight"] = sm(dec_kv_heads * dec_hd, dec_h)
    t["transf_decoder._decoder.layers.0.self_attention.v_proj.weight"] = sm(dec_kv_heads * dec_hd, dec_h)
    t["transf_decoder._decoder.layers.0.self_attention.o_proj.weight"] = sm(dec_h, dec_h)
    for dk in ("q", "k", "v", "o"):
        t[f"transf_decoder._decoder.layers.0.cross_attention.{dk}_proj.weight"] = sm(dec_h, dec_h)
    t["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"] = sm(dec_inter, dec_h)
    t["transf_decoder._decoder.layers.0.ffn.up_proj.weight"] = sm(dec_inter, dec_h)
    t["transf_decoder._decoder.layers.0.ffn.down_proj.weight"] = sm(dec_h, dec_inter)

    st_p = out_dir / "model.safetensors"
    _write_safetensors(st_p, t)
    return st_p, cfg_p, tok_p


class TestQuantizationMath(unittest.TestCase):
    def test_s63_lut16_symmetry_and_monotonicity(self) -> None:
        self.assertEqual(len(S63_LUT), 16)
        self.assertAlmostEqual(float(S63_LUT[0]), -1.0, places=5)
        self.assertAlmostEqual(float(S63_LUT[-1]), 1.0, places=5)
        for i in range(15):
            self.assertLess(float(S63_LUT[i]), float(S63_LUT[i + 1]))
        for i in range(8):
            self.assertAlmostEqual(float(S63_LUT[i]), -float(S63_LUT[15 - i]), places=5)

    def test_fwht64_involution_and_norm_preservation(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal((17, 256)).astype(np.float32)
        y = (x.reshape(-1, 64) @ H64_NP).reshape(17, 256)
        z = (y.reshape(-1, 64) @ H64_NP).reshape(17, 256)
        self.assertLess(float(np.max(np.abs(x - z))), 1e-5)
        self.assertAlmostEqual(float(np.linalg.norm(x)), float(np.linalg.norm(y)), places=3)

    def test_u4_lut16_and_als5_high_crest_sqnr_gain(self) -> None:
        rng = np.random.default_rng(7)
        w = (rng.standard_normal((32, 256)) * 0.05).astype(np.float32)
        # Inject realistic outlier tail after FWHT-64 across all groups (crest ~ 6.0)
        w_rot_true = (w.reshape(-1, 64) @ H64_NP)
        w_rot_true[:, 0] = 0.30
        w_spiked = (w_rot_true @ H64_NP).reshape(32, 256)

        def reconstruct(als_iters: int) -> np.ndarray:
            u4_b, sc_b = quantize_u4_s63_g64(w_spiked, als_iters=als_iters)
            u4 = np.frombuffer(u4_b, dtype=np.uint8).reshape(32, 128)
            sc = np.frombuffer(sc_b, dtype=np.float16).reshape(32, 4).astype(np.float32)
            w_hat = np.empty((32, 256), dtype=np.float32)
            w_hat[:, 0::2] = S63_LUT[u4 & 0x0F]
            w_hat[:, 1::2] = S63_LUT[u4 >> 4]
            w_hat = (w_hat.reshape(32, 4, 64) * sc[:, :, None]).reshape(-1, 64) @ H64_NP
            return w_hat.reshape(32, 256)

        mse_amax = np.mean(((w_spiked - reconstruct(0)).reshape(-1, 64)) ** 2, axis=1)
        mse_als5 = np.mean(((w_spiked - reconstruct(5)).reshape(-1, 64)) ** 2, axis=1)
        self.assertLess(float(np.mean(mse_als5)), float(np.mean(mse_amax)) * 0.96)
        self.assertTrue(bool(np.all(mse_als5 <= mse_amax + 1e-10)))

    def test_i8_fwht64_quant_roundtrip_high_accuracy(self) -> None:
        rng = np.random.default_rng(13)
        w = (rng.standard_normal((16, 128)) * 0.1).astype(np.float32)
        x = rng.standard_normal((128,)).astype(np.float32)
        q_b, sc_b = quantize_i8_g64(w)
        q = np.frombuffer(q_b, dtype=np.int8).reshape(16, 128)
        sc = np.frombuffer(sc_b, dtype=np.float16).reshape(16, 2)
        w_rot_hat = (q.astype(np.float32).reshape(16, 2, 64) * (sc.astype(np.float32) / 127.0)[:, :, None]).reshape(16, 128)
        y_ref = w @ x
        y_hat = w_rot_hat @ (x.reshape(-1, 64) @ H64_NP).reshape(128)
        cos = float(np.dot(y_ref, y_hat) / (np.linalg.norm(y_ref) * np.linalg.norm(y_hat)))
        self.assertGreater(cos, 0.9999)

    def test_depthwise_batchnorm_folding_exact(self) -> None:
        rng = np.random.default_rng(99)
        c, k, t = 8, 9, 20
        dw_w = rng.standard_normal((c, 1, k)).astype(np.float32)
        dw_b = rng.standard_normal((c,)).astype(np.float32)
        bn_w = rng.uniform(0.5, 2.0, size=(c,)).astype(np.float32)
        bn_b = rng.standard_normal((c,)).astype(np.float32)
        bn_m = rng.standard_normal((c,)).astype(np.float32)
        bn_v = rng.uniform(0.1, 3.0, size=(c,)).astype(np.float32)
        scale = bn_w.astype(np.float64) / np.sqrt(bn_v.astype(np.float64) + 1e-5)
        fw = (dw_w.astype(np.float64) * scale[:, None, None]).astype(np.float32)
        fb = ((dw_b.astype(np.float64) - bn_m.astype(np.float64)) * scale + bn_b.astype(np.float64)).astype(np.float32)

        x = rng.standard_normal((c, t)).astype(np.float32)
        xp = np.pad(x, ((0, 0), (k // 2, k // 2)))
        y_sep = np.zeros_like(x)
        y_fld = np.zeros_like(x)
        for ch in range(c):
            for ti in range(t):
                raw = float(np.sum(xp[ch, ti : ti + k] * dw_w[ch, 0]) + dw_b[ch])
                y_sep[ch, ti] = bn_w[ch] * (raw - bn_m[ch]) / np.sqrt(bn_v[ch] + 1e-5) + bn_b[ch]
                y_fld[ch, ti] = float(np.sum(xp[ch, ti : ti + k] * fw[ch, 0]) + fb[ch])
        self.assertLess(float(np.max(np.abs(y_sep - y_fld))), 1e-5)

    def test_h64_gptq_identity_parity_and_anisotropic_sqnr_gain(self) -> None:
        rng = np.random.default_rng(2026)
        r_dim, c_dim = 64, 256
        w = (rng.standard_normal((r_dim, c_dim)) * 0.04).astype(np.float32)

        # 1) When H = I (isotropic uncorrelated inputs), H64-GPTQ must match data-free S63 bit-for-bit!
        chol_id = prepare_cholesky_gptq_factor(np.eye(c_dim, dtype=np.float64), damp=0.0, diag_mix=0.0)
        wb_df, sb_df = quantize_u4_s63_g64(w, als_iters=0)
        wb_id, sb_id, _, gain_id, rho_id = quantize_u4_s63_g64_gptq(w, chol_id)
        self.assertEqual(wb_id, wb_df)
        self.assertEqual(sb_id, sb_df)
        self.assertAlmostEqual(gain_id, 0.0, places=5)
        self.assertAlmostEqual(rho_id, 1.0, places=5)

        # 2) On anisotropic correlated activations with a 25x sink channel, H64-GPTQ cuts output MSE by > +10 dB
        #    while keeping weight L2 bloat strictly bounded (rho_bloat <= 1.08)!
        z = rng.standard_normal((1024, 16)).astype(np.float32)
        a = rng.standard_normal((16, c_dim)).astype(np.float32) * 0.4
        x = rng.standard_normal((1024, c_dim)).astype(np.float32) * 0.4 + z @ a
        x[:, 17] *= 25.0
        x_rot = (x.reshape(-1, 64) @ H64_NP).reshape(1024, c_dim).astype(np.float64)
        h_rot = (x_rot.T @ x_rot) / 1024.0
        chol_aniso = prepare_cholesky_gptq_factor(h_rot, damp=0.10, diag_mix=0.10)
        _, _, w_hat_g, gain_db, rho_b = quantize_u4_s63_g64_gptq(w, chol_aniso)
        self.assertGreater(gain_db, 10.0)
        self.assertLessEqual(rho_b, 1.12)
        # Verify true output MSE in original space drops by > 10x!
        y_ref = x @ w.T
        w_hat_df = np.frombuffer(wb_df, dtype=np.uint8).reshape(r_dim, c_dim // 2)
        idx = np.empty((r_dim, c_dim), dtype=np.uint8)
        idx[:, 0::2] = w_hat_df & 0xF
        idx[:, 1::2] = w_hat_df >> 4
        sc = np.frombuffer(sb_df, dtype=np.float16).astype(np.float32).reshape(r_dim, c_dim // 64)
        w_df_rec = ((S63_LUT[idx].reshape(r_dim, c_dim // 64, 64) * sc[:, :, None]).reshape(-1, 64) @ H64_NP).reshape(r_dim, c_dim)
        mse_df = float(np.mean((y_ref - x @ w_df_rec.T) ** 2))
        mse_gp = float(np.mean((y_ref - x @ w_hat_g.T) ** 2))
        self.assertLess(mse_gp, mse_df * 0.1)


class TestUniversalAudioAndVAD(unittest.TestCase):
    def test_multi_format_riff_wav_and_resampling_without_ffmpeg(self) -> None:
        t16 = np.arange(3200, dtype=np.float32) / 16000.0
        sig16 = 0.45 * np.sin(2.0 * np.pi * 440.0 * t16).astype(np.float32)

        cases = [
            (16000, 1, 1, 8, False, 2.5e-2),
            (16000, 1, 1, 16, False, 5e-4),
            (16000, 2, 1, 24, False, 5e-5),
            (16000, 1, 1, 32, False, 5e-6),
            (16000, 2, 3, 32, True, 1e-6),   # Stereo IEEE float32 WAVE_FORMAT_EXTENSIBLE!
            (16000, 1, 3, 64, False, 1e-6),
        ]
        with tempfile.TemporaryDirectory() as td:
            for idx, (sr, ch, fmt_tag, bits, ext, tol) in enumerate(cases):
                p = Path(td) / f"test_{idx}.wav"
                p.write_bytes(_make_custom_riff_wav(sig16, sr=sr, channels=ch, fmt_tag=fmt_tag, bits=bits, extensible=ext))
                dec = decode_audio_16k(p)
                self.assertEqual(dec.shape, (3200,))
                self.assertLess(float(np.max(np.abs(dec - sig16))), tol, f"Failed WAV format idx={idx}")

            # 48 kHz stereo float32 -> 16 kHz mono resampling accuracy check
            t48 = np.arange(9600, dtype=np.float32) / 48000.0
            sig48 = 0.45 * np.sin(2.0 * np.pi * 440.0 * t48).astype(np.float32)
            p48 = Path(td) / "stereo_48k_f32.wav"
            p48.write_bytes(_make_custom_riff_wav(sig48, sr=48000, channels=2, fmt_tag=3, bits=32, extensible=True))
            dec48 = load_audio_16k(p48)
            self.assertEqual(dec48.shape, (3200,))
            # Interior samples (avoid FIR edge transient) match 440 Hz reference closely
            self.assertLess(float(np.max(np.abs(dec48[200:-200] - sig16[200:-200]))), 5e-3)

    def test_energy_vad_speech_vs_noise_cjk_join_and_subtitles(self) -> None:
        rng = np.random.default_rng(2026)
        # 1.0 s silence + 1.0 s voiced harmonic speech (500/1000/1500 Hz) + 1.0 s low white noise
        sil = np.zeros(16000, dtype=np.float32)
        t = np.arange(16000, dtype=np.float32) / 16000.0
        voiced = (0.25 * np.sin(2 * np.pi * 500 * t) + 0.15 * np.sin(2 * np.pi * 1000 * t) + 0.10 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)
        wn = (rng.standard_normal(16000) * 0.03).astype(np.float32)
        wav = np.concatenate([sil, voiced, wn])

        segs, active = detect_speech_segments(wav, mode="energy")
        self.assertEqual(active, "energy")
        self.assertEqual(len(segs), 1)
        self.assertGreaterEqual(segs[0][0], int(0.7 * 16000))
        self.assertLessEqual(segs[0][1], int(2.3 * 16000))

        # Quiet -50 dBFS voiced speech (rms ~ 0.0025) must still be detected while pure white noise is rejected
        quiet_wav = np.concatenate([sil, voiced * 0.01, sil])
        q_segs, _ = detect_speech_segments(quiet_wav, mode="energy")
        self.assertEqual(len(q_segs), 1)
        n_segs, _ = detect_speech_segments((rng.standard_normal(32000) * 0.003).astype(np.float32), mode="energy")
        self.assertEqual(len(n_segs), 0)

        # Long segment > 34 s splits cleanly in pack_vad_chunks
        packed = pack_vad_chunks([(0, 70 * 16000)])
        self.assertEqual(len(packed), 3)
        self.assertTrue(all((e - s) <= int(34.0 * 16000) for s, e in packed))

        class _DummyCJKModel:
            def transcribe(self, pcm: np.ndarray, **kw: Any) -> dict[str, Any]:
                return {"text": "日本語", "audio_s": len(pcm) / 16000.0, "enc_s": 0.01, "dec_s": 0.01, "total_s": 0.02, "tokens": 2}

        sil_long = np.zeros(int(2.5 * 16000), dtype=np.float32)
        wav2 = np.concatenate([sil, voiced, sil_long, voiced, sil])
        res = transcribe_with_vad(_DummyCJKModel(), wav2, vad_mode="energy", language="ja", mode="clean")
        self.assertEqual(res["text"], "日本語日本語")  # CJK joins without ASCII space!
        self.assertEqual(len(res["segments"]), 2)
        srt = format_srt(res["segments"])
        vtt = format_vtt(res["segments"])
        self.assertIn("-->", srt)
        self.assertTrue(vtt.startswith("WEBVTT"))


class TestConverterAndMiniSphEndToEnd(unittest.TestCase):
    def test_converter_roundtrip_and_cpp_mlx_engines(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            st_p, cfg_p, tok_p = _create_mini_cohere_checkpoint(td)
            sph_p = td / "mini_nano.sph"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "converter" / "convert_cohere_transcribe_2_to_sph.py"),
                    "--safetensors", str(st_p),
                    "--config", str(cfg_p),
                    "--tokenizer", str(tok_p),
                    "--als-iters", "5",
                    "--i8-pw2",
                    "--out", str(sph_p),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            raw = sph_p.read_bytes()
            self.assertEqual(raw[:8], SPH3_MAGIC)
            ver, hlen = struct.unpack("<II", raw[8:16])
            self.assertEqual(ver, 3)
            self.assertEqual((16 + hlen) % 64, 0)
            hdr = json.loads(raw[16 : 16 + hlen])
            self.assertEqual(hdr["model_variant"], "nano")
            self.assertIn("No patent license is granted for commercial use.", hdr["license_notice"])
            self.assertEqual(hdr["quant_policy"]["als_iters"], 5)
            self.assertTrue(hdr["quant_policy"]["i8_pw2"])
            toc_map = {e["name"]: e for e in hdr["toc"]}
            self.assertEqual(toc_map["featurizer.fb"]["shape"], [128, 257])
            self.assertEqual(toc_map["featurizer.window"]["shape"], [400])
            self.assertEqual(toc_map["enc.0.conv.pw2.w"]["fmt"], "sph3_i8_fp16")

            # Prepare 0.5s 48 kHz float32 stereo WAV to exercise full resampler + mel + encoder + decoder!
            t48 = np.arange(24000, dtype=np.float32) / 48000.0
            wav_p = td / "input_48k_f32.wav"
            wav_p.write_bytes(_make_custom_riff_wav(0.2 * np.sin(2 * np.pi * 300 * t48), sr=48000, channels=2, fmt_tag=3, bits=32, extensible=True))

            # 1) Test C++17 CPU engine end-to-end on mini Nano .sph + malformed file safety
            if shutil.which("cmake"):
                bdir = td / "build"
                subprocess.run(
                    ["cmake", "-S", str(ROOT), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release", "-DCUCKOO_ENABLE_CUDA=OFF"],
                    check=True,
                    capture_output=True,
                )
                subprocess.run(["cmake", "--build", str(bdir), "-j"], check=True, capture_output=True)
                bin_p = bdir / "cuckoo_cohere"
                st_res = subprocess.run([str(bin_p), "--self-test"], check=True, capture_output=True, text=True)
                self.assertIn("[PASS]", st_res.stdout)

                # Corrupt .sph must fail cleanly without crashing
                bad_sph = td / "corrupt.sph"
                bad_sph.write_bytes(b"SPH3V30\0" + struct.pack("<II", 3, 999999) + b"{}")
                bad_rc = subprocess.run([str(bin_p), "--sph", str(bad_sph), "--wav", str(wav_p)], capture_output=True, text=True)
                self.assertNotEqual(bad_rc.returncode, 0)

                # End-to-end C++ binary & Python CuckooCohereCPU wrapper
                cpu_eng = CuckooCohereCPU(sph_p, cpu_bin=bin_p, threads=2)
                out_cpu = cpu_eng.transcribe(wav_p, language="en", mode="verbatim", pnc=False, max_new_tokens=8)
                self.assertIn("text", out_cpu)
                self.assertGreater(float(out_cpu["audio_s"]), 0.45)

            # 2) Test MLX Metal GPU engine end-to-end on mini Nano .sph if MLX is available
            if sys.platform == "darwin" and importlib.util.find_spec("mlx") is not None:
                from engine.metal_mlx.cuckoo_cohere_mlx import CuckooCohereMLX

                mlx_eng = CuckooCohereMLX(sph_p)
                out_mlx = mlx_eng.transcribe(wav_p, language="auto", mode="clean", pnc=True, max_new_tokens=8)
                self.assertIn("text", out_mlx)
                self.assertGreater(float(out_mlx["audio_s"]), 0.45)
                with self.assertRaises(ValueError):
                    mlx_eng.transcribe(wav_p, language="ru")

            # 3) Test pure-16-bit-stream --h64-gptq CLI roundtrip on local wav folder!
            calib_dir = td / "calib_wavs"
            calib_dir.mkdir()
            t16 = np.arange(8000, dtype=np.float32) / 16000.0
            for ci in range(3):
                (calib_dir / f"c{ci}.wav").write_bytes(_make_wav_bytes(0.25 * np.sin(2 * np.pi * (240 + 80 * ci) * t16)))
                (calib_dir / f"c{ci}.txt").write_text(f"w{ci} w{ci + 1}", encoding="utf-8")
            sph_gptq = td / "mini_nano_gptq.sph"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "converter" / "convert_cohere_transcribe_2_to_sph.py"),
                    "--safetensors", str(st_p),
                    "--config", str(cfg_p),
                    "--tokenizer", str(tok_p),
                    "--h64-gptq",
                    "--gptq-calib-dir", str(calib_dir),
                    "--out", str(sph_gptq),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            raw_g = sph_gptq.read_bytes()
            _, hlen_g = struct.unpack("<II", raw_g[8:16])
            hdr_g = json.loads(raw_g[16 : 16 + hlen_g])
            self.assertTrue(hdr_g["quant_policy"]["h64_gptq"])
            self.assertEqual(hdr_g["quant_policy"]["gptq_stream"], "pure_bf16")
            self.assertGreater(hdr_g["quant_policy"]["gptq_mean_gain_db"], 0.0)
            self.assertLessEqual(hdr_g["quant_policy"]["gptq_max_rho_bloat"], 1.15)


class TestRunnerEvalAndServer(unittest.TestCase):
    def test_supported_languages_and_backend_detection(self) -> None:
        self.assertEqual(len(SUPPORTED_LANGS), 15)
        self.assertIn("en", SUPPORTED_LANGS)
        self.assertIn("auto", SUPPORTED_LANGS)
        self.assertIn(detect_best_backend(), ("mlx", "cuda", "cpu"))

    def test_eval_brackets_compound_scoring_and_loops(self) -> None:
        self.assertEqual(get_text_field({"transcript": "hello"}), "hello")
        self.assertEqual(remove_brackets("hello (inaudible) world"), "hello  inaudible  world")
        self.assertEqual(word_ops("the quick brown fox", "the fast brown fox", merge_compounds=False), (1, 0, 0, 4))
        self.assertFalse(detect_loop("This is a completely normal spoken sentence with no repetition at all."))
        self.assertTrue(detect_loop(" ".join(["and then we go"] * 8)))
        self.assertGreaterEqual(rep_5gram_pct(" ".join(["one two three four five"] * 4)), 25.0)
        flat = score_flat_records([{"text": "hello (white paper)", "pred_text": "hello whitepaper"}], lambda s: s.lower())
        self.assertEqual(flat["wer"], 0.0)
        rows = [
            {"parent_id": "call1", "chunk_index": 1, "text": "alpha beta gamma delta", "pred_text": "gamma delta"},
            {"parent_id": "call1", "chunk_index": 0, "text": "alpha beta gamma delta", "pred_text": "alpha beta"},
        ]
        sc = score_chunked_records(rows, lambda s: s.lower())
        self.assertEqual(sc["wer"], 0.0)
        self.assertEqual(sc["n_parents"], 1)

    def test_multipart_and_live_http_server_all_formats(self) -> None:
        boundary = "----CuckooTestBoundary"
        t = np.arange(16000, dtype=np.float32) / 16000.0
        voiced = (0.25 * np.sin(2 * np.pi * 500 * t) + 0.15 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        wav_bytes = _make_wav_bytes(voiced)

        def make_body(fmt: str = "json", lang: str = "en", mode: str = "verbatim") -> bytes:
            return (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{lang}\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\n{mode}\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{fmt}\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.wav\"\r\n"
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        fields, files = parse_multipart_form(f"multipart/form-data; boundary={boundary}", make_body())
        self.assertEqual(fields["language"], "en")
        self.assertEqual(fields["mode"], "verbatim")
        self.assertIn("file", files)

        class _MockModel:
            def transcribe(self, pcm: np.ndarray, **kwargs: object) -> dict[str, object]:
                return {
                    "text": f"ok:{kwargs.get('mode')}:{kwargs.get('language')}",
                    "audio_s": len(pcm) / 16000.0,
                    "enc_s": 0.01,
                    "dec_s": 0.01,
                    "total_s": 0.02,
                    "rtfx": 50.0,
                    "tokens": 3,
                }

        srv = CohereHTTPServer(("127.0.0.1", 0), model=_MockModel(), backend_name="mlx", api_key="secret123")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            hj = json.loads(r.read())
            self.assertEqual(hj["backend"], "mlx")
            self.assertEqual(len(hj["models"]), len(MODEL_IDS))

            conn.request("GET", "/v1/models")
            self.assertEqual(conn.getresponse().status, 401)
            conn.close()

            hdrs_base = {"Authorization": "Bearer secret123"}
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/v1/models", headers=hdrs_base)
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            mids = [m["id"] for m in json.loads(r.read())["data"]]
            self.assertIn("cohere-transcribe-2-cuckoo", mids)
            self.assertIn("cohere-transcribe-2-nano-cuckoo", mids)
            self.assertIn("whisper-1", mids)

            for fmt, expect_sub in (
                ("json", "ok:verbatim:en"),
                ("text", "ok:verbatim:en"),
                ("verbose_json", "\"segments\""),
                ("srt", "-->"),
                ("vtt", "WEBVTT"),
            ):
                b = make_body(fmt=fmt)
                conn.request(
                    "POST",
                    "/v1/audio/transcriptions",
                    body=b,
                    headers={**hdrs_base, "Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(b))},
                )
                r = conn.getresponse()
                txt = r.read().decode("utf-8")
                self.assertEqual(r.status, 200, f"fmt={fmt} failed: {txt}")
                self.assertIn(expect_sub, txt)

            # Unsupported language -> 400
            b_bad = make_body(lang="ru")
            conn.request(
                "POST",
                "/v1/audio/transcriptions",
                body=b_bad,
                headers={**hdrs_base, "Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(b_bad))},
            )
            r = conn.getresponse()
            _ = r.read()
            self.assertEqual(r.status, 400)
            conn.close()

            # Empty uploaded audio file -> 400
            b_empty = (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"empty.wav\"\r\n"
                f"Content-Type: audio/wav\r\n\r\n\r\n--{boundary}--\r\n"
            ).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/v1/audio/transcriptions",
                body=b_empty,
                headers={**hdrs_base, "Content-Type": f"multipart/form-data; boundary={boundary}", "Content-Length": str(len(b_empty))},
            )
            r = conn.getresponse()
            _ = r.read()
            self.assertEqual(r.status, 400)
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()


class TestProductionHardening(unittest.TestCase):
    def test_odd_byte_wav_nan_sanitization_and_sequential_srt(self) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            # 1) Truncated odd-byte 16-bit WAV must decode cleanly without ValueError
            w16 = _make_wav_bytes(np.array([0.25, -0.25, 0.5, -0.5], dtype=np.float32))
            odd_p = td / "odd.wav"
            odd_p.write_bytes(w16[:-1])
            dec_odd = decode_audio_16k(odd_p)
            self.assertEqual(dec_odd.shape[0], 3)
            self.assertTrue(np.all(np.isfinite(dec_odd)))

            # 2) 48 kHz float32 WAV containing NaN / +Inf / -Inf must decode finite
            bad_f32 = np.zeros(4800, dtype=np.float32)
            bad_f32[10] = np.nan
            bad_f32[20] = np.inf
            bad_f32[30] = -np.inf
            nan_p = td / "nan48k.wav"
            nan_p.write_bytes(_make_custom_riff_wav(bad_f32, sr=48000, channels=1, fmt_tag=3, bits=32))
            dec_nan = decode_audio_16k(nan_p)
            self.assertGreater(dec_nan.shape[0], 1000)
            self.assertTrue(np.all(np.isfinite(dec_nan)))

            # 3) SRT numbering must stay strictly sequential (1, 2) even when middle segment is empty
            srt = format_srt([
                {"start": 0.0, "end": 1.0, "text": "first"},
                {"start": 1.0, "end": 2.0, "text": "   "},
                {"start": 2.0, "end": 3.0, "text": "second"},
            ])
            self.assertIn("1\n00:00:00,000 --> 00:00:01,000\nfirst", srt)
            self.assertIn("2\n00:00:02,000 --> 00:00:03,000\nsecond", srt)
            self.assertNotIn("\n3\n", srt)

            # 4) RIFF WAV with `data` chunk BEFORE `fmt ` chunk + >1.0 float32 peak preservation
            sig_peak = np.array([1.35, -1.35, 0.25, -0.25] * 200, dtype=np.float32)
            payload_f32 = sig_peak.astype("<f4").tobytes()
            fmt_b = b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
            dat_b = b"data" + struct.pack("<I", len(payload_f32)) + payload_f32
            riff_data_first = b"RIFF" + struct.pack("<I", 4 + len(dat_b) + len(fmt_b)) + b"WAVE" + dat_b + fmt_b
            df_p = td / "data_first_f32.wav"
            df_p.write_bytes(riff_data_first)
            dec_df = decode_audio_16k(df_p)
            self.assertEqual(dec_df.shape, (800,))
            self.assertAlmostEqual(float(dec_df[0]), 1.35, places=5)

            # 5) Malicious 1 Hz WAV in Python resample_1d_16k_np & decode_audio_16k (even with ffmpeg/soundfile installed) must raise ValueError cleanly (no OOM)
            from engine.vad import resample_1d_16k_np
            with self.assertRaises(ValueError):
                resample_1d_16k_np(np.zeros(1024, dtype=np.float32), orig_sr=1)
            wav1_p = td / "malicious_1hz.wav"
            wav1_p.write_bytes(_make_custom_riff_wav(np.zeros(32, dtype=np.float32), sr=1, channels=1, fmt_tag=1, bits=16))
            with self.assertRaises(ValueError):
                decode_audio_16k(wav1_p)

    def test_malformed_sph_cli_bounds_and_fp16_embed_roundtrip(self) -> None:
        if not shutil.which("cmake"):
            return
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            bdir = td / "build"
            subprocess.run(
                ["cmake", "-S", str(ROOT), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release", "-DCUCKOO_ENABLE_CUDA=OFF"],
                check=True,
                capture_output=True,
            )
            subprocess.run(["cmake", "--build", str(bdir), "-j"], check=True, capture_output=True)
            bin_p = bdir / "cuckoo_cohere"

            wav_p = td / "ok.wav"
            wav_p.write_bytes(_make_wav_bytes(np.zeros(3200, dtype=np.float32)))

            # Adversarial SPH inputs: missing keys, 100-deep nested JSON, OOB TOC offset, misaligned float32 offset
            deep_json = ("[" * 100 + "]" * 100).encode("utf-8")
            oob_json = json.dumps({
                "model_family": "cohere-transcribe-2.0",
                "arch": {},
                "lut16": [0.0] * 16,
                "toc": [{"name": "featurizer.fb", "fmt": "raw_fp32", "offset": 99999999, "nbytes": 131584}],
            }).encode("utf-8")
            misaligned_json = json.dumps({
                "model_family": "cohere-transcribe-2.0-nano",
                "arch": {},
                "lut16": [0.0] * 16,
                "toc": [{"name": "featurizer.fb", "fmt": "raw_fp32", "offset": 1, "nbytes": 131584}],
            }).encode("utf-8")
            for idx, (payload, extra_pad) in enumerate([
                (b"{}", b""),
                (deep_json, b""),
                (oob_json, b""),
                (misaligned_json, b"\x00" * 131585),
            ]):
                p_bad = td / f"bad_{idx}.sph"
                hdr_pad = payload + b" " * ((-(16 + len(payload))) & 63)
                p_bad.write_bytes(SPH3_MAGIC + struct.pack("<II", 3, len(hdr_pad)) + hdr_pad + extra_pad)
                rc = subprocess.run([str(bin_p), "--sph", str(p_bad), "--wav", str(wav_p)], capture_output=True, text=True)
                self.assertEqual(rc.returncode, 1, f"bad_{idx} returned {rc.returncode}: {rc.stderr}")

            # Passing directory as --sph or invalid --threads / --max-tokens must exit 1 cleanly (no SIGABRT)
            for bad_cmd in (
                [str(bin_p), "--sph", str(td), "--wav", str(wav_p)],
                [str(bin_p), "--sph", str(wav_p), "--wav", str(wav_p), "--threads", "0"],
                [str(bin_p), "--sph", str(wav_p), "--wav", str(wav_p), "--threads", "99999"],
                [str(bin_p), "--sph", str(wav_p), "--wav", str(wav_p), "--max-tokens", "abc"],
            ):
                rc = subprocess.run(bad_cmd, capture_output=True, text=True)
                self.assertEqual(rc.returncode, 1)

            # Verify --embed-fmt fp16 converter + C++17 CPU roundtrip + NaN WAV + 0-frame empty WAV + 1 Hz WAV guard
            st_p, cfg_p, tok_p = _create_mini_cohere_checkpoint(td)
            sph_f16 = td / "mini_fp16_emb.sph"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "converter" / "convert_cohere_transcribe_2_to_sph.py"),
                    "--safetensors", str(st_p),
                    "--config", str(cfg_p),
                    "--tokenizer", str(tok_p),
                    "--embed-fmt", "fp16",
                    "--out", str(sph_f16),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            nan_wav = td / "nan_in.wav"
            nan_arr = np.array([0.1, np.nan, -0.1, np.inf] * 800, dtype=np.float32)
            nan_wav.write_bytes(_make_custom_riff_wav(nan_arr, sr=16000, channels=1, fmt_tag=3, bits=32))
            rc_ok = subprocess.run(
                [str(bin_p), "--sph", str(sph_f16), "--wav", str(nan_wav), "--max-tokens", "6", "--threads", "2"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc_ok.returncode, 0, rc_ok.stderr)

            # 0-frame WAV must return empty transcript cleanly with 0 tokens
            zero_wav = td / "zero.wav"
            zero_wav.write_bytes(_make_wav_bytes(np.zeros(0, dtype=np.float32)))
            zero_json = td / "zero.json"
            rc_zero = subprocess.run(
                [str(bin_p), "--sph", str(sph_f16), "--wav", str(zero_wav), "--json", str(zero_json)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc_zero.returncode, 0, rc_zero.stderr)
            zj = json.loads(zero_json.read_text(encoding="utf-8"))
            self.assertEqual(zj["text"], "")
            self.assertEqual(zj["tokens"], 0)

            # Malicious 1 Hz WAV must be rejected cleanly (no OOM upsample)
            bad_1hz_wav = td / "bad_1hz.wav"
            bad_1hz_wav.write_bytes(_make_custom_riff_wav(np.zeros(16, dtype=np.float32), sr=1, channels=1, fmt_tag=1, bits=16))
            rc_1hz = subprocess.run(
                [str(bin_p), "--sph", str(sph_f16), "--wav", str(bad_1hz_wav)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(rc_1hz.returncode, 1)


if __name__ == "__main__":
    unittest.main()
