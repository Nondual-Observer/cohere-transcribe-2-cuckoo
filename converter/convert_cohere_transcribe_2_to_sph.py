#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_cohere_transcribe_2_to_sph.py
================================================================================
Data-free converter: packs `CohereLabs/cohere-transcribe-2.0` (2.15B BF16,
4.29 GB) into ONE autonomous cross-platform SPH3V30 v3 container
(`cohere_transcribe_2_cuckoo.sph`, ~1.16 GB).

Features:
  - FWHT-64 orthonormal rotation along input axis (`fwht_axis=1`, `scale_group=64`)
  - S63 symmetric 4-bit Gaussian LUT16 (`sph3_u4_fp16`) on encoder/decoder linears
    (including Conformer pointwise_conv1/2 squeezed from [R, C, 1] -> [R, C])
  - Exact float64 BatchNorm1d folding into depthwise_conv (zero BN at runtime!)
  - Anchor protection (`sph3_i8_fp16` / `raw_fp16`): `pre_encode.out`,
    `encoder_bridge`, `token_embedding` (tied with `lm_head`), plus optional
    `--i8-enc-layers` / `--i8-dec-layers` for KL-guided promotion
  - Bundled `preprocessor.featurizer.fb`, `window`, and self-contained SentencePiece
    vocab JSON (zero HuggingFace / tokenizers / transformers dependency at runtime!)
================================================================================
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import mmap
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.linalg import cholesky as _scipy_cholesky
    from scipy.linalg import solve_triangular as _scipy_solve_triangular
except Exception:  # pragma: no cover - pure NumPy fallback
    _scipy_cholesky = None
    _scipy_solve_triangular = None

SPH3_MAGIC = b"SPH3V30\0"
S63_POS = np.array(
    [0.04814, 0.14543, 0.24589, 0.35224, 0.46844, 0.60124, 0.76462, 1.00000],
    dtype=np.float32,
)
S63_LUT = np.concatenate([-S63_POS[::-1], S63_POS]).astype(np.float32)
S63_THRESH = (S63_LUT[:-1] + S63_LUT[1:]) * 0.5


def make_h64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        h = np.block([[h, h], [h, -h]]) / math.sqrt(2.0)
    return np.ascontiguousarray(h, dtype=np.float32)


H64_NP = make_h64_np()


def quantize_u4_s63_g64(w_f32: np.ndarray, als_iters: int = 0) -> tuple[bytes, bytes]:
    R, C = w_f32.shape
    if (C % 64) != 0:
        raise ValueError(f"Expected C % 64 == 0, got {w_f32.shape}")
    w_rot = w_f32.astype(np.float32, copy=False).reshape(-1, 64) @ H64_NP
    amax = np.maximum(np.max(np.abs(w_rot), axis=1, keepdims=True), 1e-8)
    if als_iters > 0:
        rms = np.sqrt(np.mean(w_rot * w_rot, axis=1, keepdims=True)) + 1e-8

        def _fit_als(sc_init: np.ndarray, n_it: int) -> tuple[np.ndarray, np.ndarray]:
            sc = np.maximum(sc_init.copy(), 1e-8)
            for _ in range(n_it):
                idx_t = np.searchsorted(S63_THRESH, np.clip(w_rot / sc, -1.0, 1.0))
                c = S63_LUT[idx_t]
                denom = np.sum(c * c, axis=1, keepdims=True) + 1e-12
                sc = np.maximum(np.sum(w_rot * c, axis=1, keepdims=True) / denom, 1e-8)
            sc16 = sc.astype(np.float16)
            sc32 = np.maximum(sc16.astype(np.float32), 1e-8)
            c16 = S63_LUT[np.searchsorted(S63_THRESH, np.clip(w_rot / sc32, -1.0, 1.0))]
            mse = np.mean((w_rot - sc32 * c16) ** 2, axis=1, keepdims=True)
            return sc16, mse

        sc0, mse0 = _fit_als(amax, 0)
        sc_a, mse_a = _fit_als(amax, als_iters)
        sc_b, mse_b = _fit_als(np.minimum(amax, 2.5 * rms), als_iters)
        sc_f16 = np.where(mse_a < mse0, sc_a, sc0)
        best_mse = np.minimum(mse0, mse_a)
        sc_f16 = np.where(mse_b < best_mse, sc_b, sc_f16)
    else:
        sc_f16 = amax.astype(np.float16)
    sc_f32 = sc_f16.astype(np.float32)
    xn = np.clip(w_rot / np.maximum(sc_f32, 1e-8), -1.0, 1.0)
    idx = np.searchsorted(S63_THRESH, xn).astype(np.uint8).reshape(R, C // 2, 2)
    packed = (idx[:, :, 0] | (idx[:, :, 1] << 4)).astype(np.uint8)
    return (
        np.ascontiguousarray(packed).tobytes(),
        np.ascontiguousarray(sc_f16.reshape(R, C // 64)).tobytes(),
    )


def quantize_i8_g64(w_f32: np.ndarray) -> tuple[bytes, bytes]:
    R, C = w_f32.shape
    if (C % 64) != 0:
        raise ValueError(f"Expected C % 64 == 0, got {w_f32.shape}")
    w_rot = w_f32.astype(np.float32, copy=False).reshape(-1, 64) @ H64_NP
    amax = np.maximum(np.max(np.abs(w_rot), axis=1, keepdims=True), 1e-8)
    sc_f16 = amax.astype(np.float16)
    step = np.maximum(sc_f16.astype(np.float32), 1e-8) / 127.0
    q = np.clip(np.rint(w_rot / step), -127, 127).astype(np.int8)
    return (
        np.ascontiguousarray(q.reshape(R, C)).tobytes(),
        np.ascontiguousarray(sc_f16.reshape(R, C // 64)).tobytes(),
    )


def dequant_u4_s63_g64(wb: bytes, sb: bytes, R: int, C: int) -> np.ndarray:
    """Reconstruct [R, C] float32 matrix from packed S63 u4 nibbles + fp16 group-64 scales."""
    p = np.frombuffer(wb, dtype=np.uint8).reshape(R, C // 2)
    idx = np.empty((R, C), dtype=np.uint8)
    idx[:, 0::2] = p & 0xF
    idx[:, 1::2] = (p >> 4) & 0xF
    sc = np.frombuffer(sb, dtype=np.float16).astype(np.float32).reshape(R, C // 64)
    w_rot = S63_LUT[idx].reshape(R, C // 64, 64) * sc[:, :, None]
    return (w_rot.reshape(-1, 64) @ H64_NP).reshape(R, C)


def dequant_i8_g64(wb: bytes, sb: bytes, R: int, C: int) -> np.ndarray:
    """Reconstruct [R, C] float32 matrix from FWHT-64 INT8 weights + fp16 group-64 scales."""
    q = np.frombuffer(wb, dtype=np.int8).astype(np.float32).reshape(R, C // 64, 64)
    sc = np.frombuffer(sb, dtype=np.float16).astype(np.float32).reshape(R, C // 64, 1)
    w_rot = q * (sc / 127.0)
    return (w_rot.reshape(-1, 64) @ H64_NP).reshape(R, C)


def compute_h_rot_from_arrays(xs: list[np.ndarray]) -> np.ndarray:
    """Accumulate rotated activation Hessian H_rot = (X_rot^T @ X_rot) / N in float64."""
    x_all = np.concatenate(xs, axis=0).astype(np.float32, copy=False)
    n_tok, c_dim = x_all.shape
    x_rot = (x_all.reshape(-1, 64) @ H64_NP).reshape(n_tok, c_dim)
    # Accumulate in float64 chunks to avoid holding a full float64 copy of X_rot in RAM
    h_acc = np.zeros((c_dim, c_dim), dtype=np.float64)
    step = 4096
    for i0 in range(0, n_tok, step):
        xb = x_rot[i0 : i0 + step].astype(np.float64)
        h_acc += xb.T @ xb
    return h_acc / float(max(1, n_tok))


def prepare_cholesky_gptq_factor(
    h_rot_f64: np.ndarray,
    damp: float = 0.10,
    diag_mix: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Precompute group-aligned block-permuted upper-triangular Cholesky factor U of H^{-1}
    such that U^T @ U == (H_reg[perm, perm])^{-1}.

    Parameters:
      - `diag_mix`: shrinkage toward diag(H) to prevent out-of-distribution weight bloat (`rho_bloat`).
      - `damp`: Tikhonov diagonal damping relative to mean(diag(H)).
    """
    c_dim = int(h_rot_f64.shape[0])
    if c_dim == 0 or (c_dim % 64) != 0:
        return None
    n_grp = c_dim // 64
    h_raw = 0.5 * (h_rot_f64 + h_rot_f64.T)
    diag = np.diag(h_raw).copy()
    mean_diag = float(np.mean(diag))
    if not math.isfinite(mean_diag) or mean_diag <= 1e-18:
        return None

    h_reg = h_raw.copy()
    if diag_mix > 0.0:
        h_reg *= 1.0 - diag_mix
        h_reg[np.diag_indices(c_dim)] += diag_mix * diag
    if damp > 0.0:
        h_reg[np.diag_indices(c_dim)] += damp * mean_diag

    # Group-aligned descending-Hessian ordering preserves scale_group=64 boundaries!
    grp_scores = diag.reshape(n_grp, 64).mean(axis=1)
    grp_order = np.argsort(-grp_scores, kind="stable")
    perm = np.empty(c_dim, dtype=np.int64)
    for m, g in enumerate(grp_order):
        sub_ord = np.argsort(-diag[g * 64 : (g + 1) * 64], kind="stable")
        perm[m * 64 : (m + 1) * 64] = g * 64 + sub_ord
    inv_perm = np.argsort(perm)

    hp = h_reg[np.ix_(perm, perm)]
    eye_c = np.eye(c_dim, dtype=np.float64)
    for extra_d in (0.0, 0.02, 0.05, 0.15):
        try:
            hp_try = hp if extra_d == 0.0 else hp.copy()
            if extra_d > 0.0:
                hp_try[np.diag_indices(c_dim)] += extra_d * mean_diag
            if _scipy_cholesky is not None and _scipy_solve_triangular is not None:
                l_h = _scipy_cholesky(hp_try, lower=True, check_finite=False)
                l_inv = _scipy_solve_triangular(l_h, eye_c, lower=True, check_finite=False)
                hpinv = l_inv.T @ l_inv
                u_mat = _scipy_cholesky(hpinv, lower=False, check_finite=False).astype(np.float32)
            else:
                l_h = np.linalg.cholesky(hp_try)
                l_inv = np.linalg.solve(l_h, eye_c)
                hpinv = l_inv.T @ l_inv
                u_mat = np.linalg.cholesky(hpinv).T.astype(np.float32)
            return (perm, inv_perm, grp_order, u_mat, h_raw)
        except np.linalg.LinAlgError:
            continue
    return None


def quantize_u4_s63_g64_gptq(
    w_f32: np.ndarray,
    chol_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    als_iters: int = 0,
) -> tuple[bytes, bytes, np.ndarray, float, float]:
    """
    Clean-room block-permuted Cholesky H64-GPTQ on our S63_LUT16 (`scale_group=64`).
    When H = I (diagonal U), produces bit-exact output to data-free `quantize_u4_s63_g64`.

    Returns `(wb, sb, w_orig_hat_f32, hessian_gain_db, rho_bloat)`.
    """
    r_dim, c_dim = w_f32.shape
    if (c_dim % 64) != 0:
        raise ValueError(f"Expected C % 64 == 0, got {w_f32.shape}")
    n_grp = c_dim // 64
    if chol_pack is None:
        wb, sb = quantize_u4_s63_g64(w_f32, als_iters=als_iters)
        return wb, sb, dequant_u4_s63_g64(wb, sb, r_dim, c_dim), 0.0, 1.0

    perm, inv_perm, grp_order, u_mat, h_raw = chol_pack
    w_rot = (w_f32.astype(np.float32, copy=False).reshape(-1, 64) @ H64_NP).reshape(r_dim, c_dim)

    # Data-free baseline error tr(dW0 H_raw dW0^T) and weight L2 norm for exact telemetry & safeguard
    am0 = np.maximum(np.max(np.abs(w_rot.reshape(r_dim, n_grp, 64)), axis=2, keepdims=True), 1e-8).astype(np.float16).astype(np.float32)
    q0_idx = np.searchsorted(S63_THRESH, np.clip(w_rot.reshape(r_dim, n_grp, 64) / np.maximum(am0, 1e-8), -1.0, 1.0))
    dw0 = w_rot - (S63_LUT[q0_idx] * am0).reshape(r_dim, c_dim)
    norm_df = float(np.linalg.norm(dw0)) + 1e-12
    dw0_64 = dw0.astype(np.float64)
    err_df = float(np.sum((dw0_64 @ h_raw) * dw0_64)) + 1e-18

    wp = w_rot[:, perm].astype(np.float32, copy=True)
    qp = np.empty((r_dim, c_dim), dtype=np.uint8)
    scales_f16 = np.empty((r_dim, n_grp), dtype=np.float16)

    for m in range(n_grp):
        b0, b1 = m * 64, (m + 1) * 64
        orig_g = int(grp_order[m])
        amax = np.maximum(np.max(np.abs(wp[:, b0:b1]), axis=1, keepdims=True), 1e-8)
        sc16 = amax.astype(np.float16)
        scales_f16[:, orig_g] = sc16[:, 0]
        sc32 = np.maximum(sc16.astype(np.float32), 1e-8)
        inv_sc32 = 1.0 / sc32

        err_blk = np.empty((r_dim, 64), dtype=np.float32)
        for j in range(64):
            col = b0 + j
            w_col = wp[:, col : col + 1]
            idx_c = np.searchsorted(S63_THRESH, np.clip(w_col * inv_sc32, -1.0, 1.0)).astype(np.uint8)
            qp[:, col] = idx_c[:, 0]
            w_hat = S63_LUT[idx_c] * sc32
            err = (w_col - w_hat) * (1.0 / float(u_mat[col, col]))
            err_blk[:, j] = err[:, 0]
            if j + 1 < 64:
                wp[:, col + 1 : b1] -= err * u_mat[col : col + 1, col + 1 : b1]
        if b1 < c_dim:
            wp[:, b1:c_dim] -= err_blk @ u_mat[b0:b1, b1:c_dim]

    q_orig = qp[:, inv_perm]
    w_rot_hat = (S63_LUT[q_orig].reshape(r_dim, n_grp, 64) * scales_f16.astype(np.float32)[:, :, None]).reshape(r_dim, c_dim)
    dw_g = w_rot - w_rot_hat
    rho_bloat = float(np.linalg.norm(dw_g)) / norm_df
    dw_g64 = dw_g.astype(np.float64)
    err_gp = float(np.sum((dw_g64 @ h_raw) * dw_g64)) + 1e-18
    gain_db = 10.0 * math.log10(err_df / err_gp)

    if err_gp > err_df:
        wb, sb = quantize_u4_s63_g64(w_f32, als_iters=als_iters)
        return wb, sb, dequant_u4_s63_g64(wb, sb, r_dim, c_dim), 0.0, 1.0

    w_orig_hat = (w_rot_hat.reshape(-1, 64) @ H64_NP).reshape(r_dim, c_dim)
    q_pair = q_orig.reshape(r_dim, c_dim // 2, 2)
    packed = (q_pair[:, :, 0] | (q_pair[:, :, 1] << 4)).astype(np.uint8)
    return (
        np.ascontiguousarray(packed).tobytes(),
        np.ascontiguousarray(scales_f16).tobytes(),
        w_orig_hat,
        gain_db,
        rho_bloat,
    )


class SafeTensorsMMap:
    """Zero-dependency mmap reader for .safetensors (supports BF16/F16/F32/I64)."""

    def __init__(self, path: str | Path) -> None:
        self._fp = open(path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", self._mm[:8])[0]
        self._hdr = json.loads(self._mm[8 : 8 + hdr_len].decode("utf-8"))
        self._base = 8 + hdr_len

    def __enter__(self) -> "SafeTensorsMMap":
        return self

    def __exit__(self, *args: Any) -> None:
        self._mm.close()
        self._fp.close()

    def get_f32(self, key: str) -> np.ndarray:
        meta = self._hdr[key]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        s0, s1 = meta["data_offsets"]
        buf = memoryview(self._mm)[self._base + s0 : self._base + s1]
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        if dtype == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
        if dtype == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {key}")


def load_tensor_f32(f: SafeTensorsMMap, key: str) -> np.ndarray:
    return f.get_f32(key)


def extract_compact_vocab(tokenizer_json_path: Path, decoder_start_id: int | None = None) -> bytes:
    """Pack minimal self-contained vocab array + special IDs (~220 KB) for zero-dep decoding."""
    tok = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    raw_vocab = tok["model"]["vocab"]
    if isinstance(raw_vocab, dict):
        pieces = [""] * len(raw_vocab)
        for piece, idx in raw_vocab.items():
            pieces[int(idx)] = piece
    else:
        pieces = [item[0] for item in raw_vocab]
    added = {t["content"]: int(t["id"]) for t in tok.get("added_tokens", [])}
    special_ids = sorted(
        int(t["id"]) for t in tok.get("added_tokens", []) if t.get("special", False)
    )
    if decoder_start_id is None:
        if len(pieces) > 13764 and pieces[13764] == "\u2581":
            decoder_start_id = 13764
        elif "\u2581" in pieces:
            decoder_start_id = pieces.index("\u2581")
        else:
            decoder_start_id = min(13764, max(0, len(pieces) - 1))
    langs = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
    payload = {
        "vocab": pieces,
        "special_ids": special_ids,
        "tokens": {
            "decoder_start": int(decoder_start_id),
            "startofcontext": added["<|startofcontext|>"],
            "startoftranscript": added["<|startoftranscript|>"],
            "pnc": added["<|pnc|>"],
            "nopnc": added["<|nopnc|>"],
            "clean": added["<|clean|>"],
            "verbatim": added["<|verbatim|>"],
            "unklang": added["<|unklang|>"],
            "eos": added["<|endoftext|>"],
            "pad": added["<pad>"],
        },
        "languages": {lang: added[f"<|{lang}|>"] for lang in langs},
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def parse_int_list(s: str) -> set[int]:
    if not s.strip():
        return set()
    return {int(x.strip()) for x in s.split(",") if x.strip()}


FLEURS_13_NON_EN = (
    ("ar", "ar_eg"),
    ("de", "de_de"),
    ("el", "el_gr"),
    ("es", "es_419"),
    ("fr", "fr_fr"),
    ("it", "it_it"),
    ("ja", "ja_jp"),
    ("ko", "ko_kr"),
    ("nl", "nl_nl"),
    ("pl", "pl_pl"),
    ("pt", "pt_br"),
    ("vi", "vi_vn"),
    ("zh", "cmn_hans_cn"),
)


def _slaney_mel_fb_f32(sr: int = 16000, n_fft: int = 512, n_mels: int = 128) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz2m(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.where(x >= min_log_hz, min_log_mel + np.log(np.maximum(x, 1e-12) / min_log_hz) / logstep, x / f_sp)

    def m2hz(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return np.where(x >= min_log_mel, min_log_hz * np.exp(logstep * (x - min_log_mel)), f_sp * x)

    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float64)
    mel_f = m2hz(np.linspace(hz2m(0.0), hz2m(sr / 2.0), n_mels + 2, dtype=np.float64))
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    w = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        w[i] = np.maximum(0.0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    w *= (2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels]))[:, None]
    return w.astype(np.float32)


def _extract_mel_f32(wav: np.ndarray, fb_f32: np.ndarray, win512_f32: np.ndarray) -> np.ndarray:
    x = wav.astype(np.float32, copy=True).reshape(-1)
    n_s = x.shape[0]
    if n_s < 160:
        x = np.pad(x, (0, 160 - n_s))
        n_s = x.shape[0]
    if n_s > 1:
        x[1:] = x[1:] - 0.97 * x[:-1]
    xp = np.pad(x, (256, 256), mode="constant")
    n_stft = (xp.shape[0] - 512) // 160 + 1
    t_len = max(1, min(n_stft, n_s // 160))
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(t_len, 512), strides=(xp.strides[0] * 160, xp.strides[0])
    )
    spec = np.fft.rfft(frames * win512_f32[None, :], axis=1)
    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    mel = np.log(power @ fb_f32.T + (2.0 ** -24)).astype(np.float32)
    mean = mel.mean(axis=0, keepdims=True)
    if t_len > 1:
        var = ((mel - mean) ** 2).sum(axis=0, keepdims=True) / float(t_len - 1)
        mel = (mel - mean) / (np.sqrt(var) + 1e-5)
    else:
        mel = mel - mean
    return mel


def _encode_sp_greedy(text: str, vocab_payload: dict[str, Any], lang: str, mode: str = "verbatim", pnc: bool = True) -> list[int]:
    """Zero-dependency longest-match SentencePiece + <0xXX> UTF-8 fallback encoder for decoder calibration."""
    t_map = vocab_payload["tokens"]
    langs = vocab_payload["languages"]
    lang_id = langs.get(lang, t_map["unklang"])
    prompt = [
        t_map["decoder_start"],
        t_map["startofcontext"],
        t_map["startoftranscript"],
        t_map["pnc"] if pnc else t_map["nopnc"],
        t_map[mode],
        lang_id,
    ]
    pieces: list[str] = vocab_payload["vocab"]
    special = set(int(x) for x in vocab_payload["special_ids"])
    piece_to_id = {p: i for i, p in enumerate(pieces) if i not in special and p}
    byte_to_id = {int(p[3:5], 16): i for i, p in enumerate(pieces) if len(p) == 6 and p.startswith("<0x") and p.endswith(">")}
    max_len = min(24, max((len(p) for p in piece_to_id), default=1))

    clean_t = " ".join((text or "").strip().split())
    # Normalize ALL-CAPS corpora (e.g. LibriSpeech) to natural sentence-case so SentencePiece
    # emits real lowercase English subwords rather than shattered single capital letters!
    if clean_t and any(ch.isalpha() for ch in clean_t) and clean_t == clean_t.upper():
        clean_t = clean_t[0].upper() + clean_t[1:].lower()
        clean_t = clean_t.replace(" i ", " I ").replace(" i'", " I'")
        if pnc and clean_t[-1] not in ".?!":
            clean_t += "."
    s = ("\u2581" + clean_t).replace(" ", "\u2581")
    ids: list[int] = list(prompt)
    i = 0
    n = len(s)
    while i < n and len(ids) < 120:
        matched = False
        for ln in range(min(max_len, n - i), 0, -1):
            sub = s[i : i + ln]
            tid = piece_to_id.get(sub)
            if tid is not None:
                ids.append(tid)
                i += ln
                matched = True
                break
        if not matched:
            for b in s[i].encode("utf-8"):
                bt = byte_to_id.get(b)
                if bt is not None:
                    ids.append(bt)
            i += 1
    ids.append(t_map["eos"])
    return ids[:120]


def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return ((xf / rms) * w).astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    xf = np.clip(x.astype(np.float32), -40.0, 40.0)
    return xf / (1.0 + np.exp(-xf))


def _apply_rope_np(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    # x: [H, L, D], cos/sin: [L, D]
    half = x.shape[-1] // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos[None, :, :] + rot * sin[None, :, :]


def _build_rope_np(max_len: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim)))
    freqs = np.arange(max_len, dtype=np.float64)[:, None] * inv_freq[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _load_or_build_gptq_calibration(
    n_en: int = 64,
    per_lang_fleurs: int = 4,
    calib_cache: str = "",
    calib_dir: str = "",
) -> list[tuple[str, np.ndarray, str]]:
    """
    Load disjoint validation calibration clips `(lang, wav_16k_f32, transcript)` from:
      1) `--gptq-calib-cache` `.npz` file if present on disk (~0.15s load),
      2) `--gptq-calib-dir` local folder of `.wav` files (offline reproducible mode), or
      3) Disjoint `validation` splits of `openslr/librispeech_asr` (`other`, 50% clean + 50% multi-SNR noise/babble)
         and `google/fleurs` (all 13 non-English Cohere languages), saving to `--gptq-calib-cache` if provided.
    """
    cache_p = Path(calib_cache) if calib_cache else None
    if cache_p is not None and cache_p.exists():
        z = np.load(cache_p, allow_pickle=False)
        langs = z["langs"].tolist()
        texts = z["texts"].tolist()
        out = [(str(langs[i]), z[f"wav_{i}"].astype(np.float32) / 32767.0, str(texts[i])) for i in range(len(langs))]
        print(f"[CALIB CACHE] Loaded {len(out)} clips ({sum(len(w) for _, w, _ in out)/16000/60:.1f} min) from {cache_p}", flush=True)
        return out

    if calib_dir:
        import sys
        cdir = Path(calib_dir)
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from engine.vad import decode_audio_16k
        out_local: list[tuple[str, np.ndarray, str]] = []
        for wp in sorted(cdir.glob("*.wav")):
            arr16 = np.ascontiguousarray(decode_audio_16k(wp)[: 18 * 16000], dtype=np.float32)
            txt_p = wp.with_suffix(".txt")
            txt = txt_p.read_text(encoding="utf-8").strip() if txt_p.exists() else ""
            out_local.append(("en", arr16, txt))
        if not out_local:
            raise ValueError(f"No .wav files found in --gptq-calib-dir {cdir}")
        print(f"[CALIB LOCAL] Loaded {len(out_local)} wav clips from {cdir}", flush=True)
        return out_local

    import soundfile as sf
    from scipy.signal import resample_poly

    def _to_16k(arr: np.ndarray, sr: int) -> np.ndarray:
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            g = math.gcd(16000, int(sr))
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        return np.ascontiguousarray(arr[: 18 * 16000], dtype=np.float32)

    from datasets import Audio, load_dataset

    def _decode_row(ao: dict[str, Any]) -> np.ndarray:
        if ao.get("bytes") is not None:
            arr, sr = sf.read(io.BytesIO(ao["bytes"]), dtype="float32")
        elif ao.get("array") is not None:
            arr, sr = np.asarray(ao["array"], dtype=np.float32), int(ao["sampling_rate"])
        else:
            arr, sr = sf.read(ao["path"], dtype="float32")
        return _to_16k(arr, sr)

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261213)
    calib: list[tuple[str, np.ndarray, str]] = []
    print(f"[CALIB] Loading {n_en} English validation clips (openslr/librispeech_asr other/validation)...", flush=True)
    ds_ls = load_dataset("openslr/librispeech_asr", "other", split="validation", streaming=True).cast_column("audio", Audio(decode=False))
    en_buf: list[tuple[np.ndarray, str]] = []
    for row in ds_ls:
        wav = _decode_row(row["audio"])
        if len(wav) >= 2 * 16000:
            en_buf.append((wav, str(row.get("text", ""))))
        if len(en_buf) >= n_en + 16:
            break

    half = n_en // 2
    for i in range(half):
        calib.append(("en", en_buf[i][0], en_buf[i][1]))
    for i in range(half, n_en):
        clean, txt = en_buf[i][0].copy(), en_buf[i][1]
        sig_rms = float(np.sqrt(np.mean(clean * clean))) + 1e-6
        snr_db = float(rng.uniform(-2.0, 11.0))
        noise_rms_t = sig_rms / (10.0 ** (snr_db / 20.0))
        mode = i % 3
        if mode == 0:
            wn = rng.standard_normal(len(clean)).astype(np.float32)
            freqs = np.fft.rfftfreq(len(clean), d=1.0 / 16000.0)
            noise = np.fft.irfft(np.fft.rfft(wn) / np.sqrt(np.maximum(freqs, 20.0)), n=len(clean)).astype(np.float32)
            t_ax = np.arange(len(clean), dtype=np.float32) / 16000.0
            noise += 0.25 * float(np.std(noise)) * np.sin(2.0 * np.pi * 60.0 * t_ax)
        elif mode == 1:
            bab = en_buf[(i + 13) % len(en_buf)][0]
            if len(bab) < len(clean):
                bab = np.tile(bab, (len(clean) // len(bab)) + 1)
            noise = bab[: len(clean)].copy()
        else:
            bab = en_buf[(i + 7) % len(en_buf)][0]
            if len(bab) < len(clean):
                bab = np.tile(bab, (len(clean) // len(bab)) + 1)
            noise = 0.6 * bab[: len(clean)] + 0.4 * rng.standard_normal(len(clean)).astype(np.float32) * sig_rms
            echo = np.zeros_like(clean)
            if len(clean) > 1008:
                echo[448:] += 0.28 * clean[:-448]
                echo[1008:] += 0.14 * clean[:-1008]
            clean = clean + echo
        n_rms = float(np.sqrt(np.mean(noise * noise))) + 1e-8
        mixed = np.clip(clean + noise * (noise_rms_t / n_rms), -1.0, 1.0).astype(np.float32)
        calib.append(("en", mixed, txt))

    if per_lang_fleurs > 0:
        print(f"[CALIB] Streaming {per_lang_fleurs} validation clips x 13 non-English languages (google/fleurs validation)...", flush=True)
        for lang_code, fl_cfg in FLEURS_13_NON_EN:
            ds_f = load_dataset("google/fleurs", fl_cfg, split="validation", streaming=True).cast_column("audio", Audio(decode=False))
            got = 0
            for row in ds_f:
                wav = _decode_row(row["audio"])
                if len(wav) >= int(1.5 * 16000):
                    txt = str(row.get("raw_transcription") or row.get("transcription") or "")
                    calib.append((lang_code, wav, txt))
                    got += 1
                if got >= per_lang_fleurs:
                    break
            print(f"  +{got} {lang_code}", end="", flush=True)
        print("", flush=True)

    print(f"[CALIB READY in {time.perf_counter()-t0:.1f}s] {len(calib)} disjoint validation clips ({sum(len(w) for _, w, _ in calib)/16000/60:.1f} min)", flush=True)
    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, Any] = {
            "langs": np.array([c[0] for c in calib], dtype=object),
            "texts": np.array([c[2] for c in calib], dtype=object),
        }
        # Store as standard unicode arrays + int16 PCM so allow_pickle=False works cleanly!
        save_dict["langs"] = np.array([c[0] for c in calib], dtype="<U8")
        save_dict["texts"] = np.array([c[2] for c in calib])
        for i, (_, w, _) in enumerate(calib):
            save_dict[f"wav_{i}"] = np.clip(np.round(w * 32767.0), -32768, 32767).astype(np.int16)
        np.savez_compressed(cache_p, **save_dict)
        print(f"[CALIB CACHED] -> {cache_p} ({cache_p.stat().st_size / 1e6:.1f} MB)", flush=True)
    return calib


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert CohereLabs/cohere-transcribe-2.0 (or -nano) into self-contained SPH3V30 .sph"
    )
    ap.add_argument("--hf-repo", default="", help="Optional HF repo ID (e.g. CohereLabs/cohere-transcribe-2.0) or local dir to auto-resolve files")
    ap.add_argument("--preset", choices=["", "2b", "nano"], default="", help="Canonical release preset ('2b' = 1.148 GB base_q4; 'nano' = 288 MB dec_pw2_i8_enc_als5)")
    ap.add_argument("--safetensors", default="", help="Path to Cohere model.safetensors")
    ap.add_argument("--config", default="", help="Path to config.json")
    ap.add_argument("--tokenizer", default="", help="Path to tokenizer.json")
    ap.add_argument("--out", default="cohere_transcribe_2_cuckoo.sph")
    ap.add_argument("--embed-fmt", choices=["fp16", "i8", "u4"], default="i8", help="Format for tied token_embedding/lm_head")
    ap.add_argument("--i8-enc-layers", default="", help="Comma-separated encoder layer indices to keep in INT8 (e.g. '0,47')")
    ap.add_argument("--i8-dec-layers", default="", help="Comma-separated decoder layer indices to keep in INT8 (e.g. '0,7')")
    ap.add_argument("--i8-pw2", action="store_true", help="Keep all Conformer conv.pointwise_conv2 matrices in INT8")
    ap.add_argument("--i8-down-proj", action="store_true", help="Keep all FFN down_proj matrices (enc & dec) in INT8")
    ap.add_argument("--als-iters", type=int, default=0, help="Data-free L2-optimal ALS scale fitting iterations per group of 64 (0=max)")
    ap.add_argument("--h64-gptq", action="store_true", help="Enable clean-room block-permuted Cholesky H64-GPTQ using disjoint validation audio")
    ap.add_argument("--gptq-damp", type=float, default=0.10, help="Tikhonov diagonal damping for H64-GPTQ projections (default 0.10)")
    ap.add_argument("--gptq-damp-down", type=float, default=0.12, help="Tikhonov diagonal damping for SwiGLU down_proj (default 0.12)")
    ap.add_argument("--gptq-diag-mix", type=float, default=0.10, help="Diagonal shrinkage mix to bound rho_bloat <= 1.06 (default 0.10)")
    ap.add_argument("--gptq-sequential", action="store_true", help="Propagate quantized activations layer-by-layer (default off: pure 16-bit stream)")
    ap.add_argument("--gptq-calib-cache", default="", help="Optional .npz file to load/save disjoint validation calibration clips")
    ap.add_argument("--gptq-calib-dir", default="", help="Optional local folder of .wav (+ optional .txt) calibration clips")
    ap.add_argument("--gptq-n-en", type=int, default=64, help="Number of English dev-other clips (50%% clean + 50%% noisy/babble)")
    ap.add_argument("--gptq-n-fleurs", type=int, default=4, help="Validation clips per non-English language from FLEURS (x13)")
    ap.add_argument("--tier", default="base_q4", help="Profile label stored in header")
    args = ap.parse_args()

    if args.preset == "2b":
        if not args.hf_repo and not args.safetensors:
            args.hf_repo = "CohereLabs/cohere-transcribe-2.0"
        if args.h64_gptq and args.tier == "base_q4":
            args.tier = "h64_gptq_i8_pw2" if args.i8_pw2 else "h64_gptq_q4"
    elif args.preset == "nano":
        if not args.hf_repo and not args.safetensors:
            args.hf_repo = "CohereLabs/cohere-transcribe-2.0-nano"
        args.i8_pw2 = True
        if not args.i8_dec_layers:
            args.i8_dec_layers = "0,1,2,3"
        if not args.h64_gptq and args.als_iters == 0:
            args.als_iters = 5
        if args.tier == "base_q4":
            args.tier = "nano_h64_gptq_dec_pw2_i8" if args.h64_gptq else "nano_dec_pw2_i8_enc_als5"
        if args.out == "cohere_transcribe_2_cuckoo.sph":
            args.out = "cohere_transcribe_2_nano_cuckoo.sph"

    if args.hf_repo:
        p_dir = Path(args.hf_repo)
        if not p_dir.is_dir():
            from huggingface_hub import snapshot_download
            p_dir = Path(snapshot_download(args.hf_repo, allow_patterns=["model.safetensors", "config.json", "tokenizer.json"]))
        if not args.safetensors:
            args.safetensors = str(p_dir / "model.safetensors")
        if not args.config:
            args.config = str(p_dir / "config.json")
        if not args.tokenizer:
            args.tokenizer = str(p_dir / "tokenizer.json")

    if not (args.safetensors and args.config and args.tokenizer):
        ap.error("Provide either --hf-repo / --preset or all three of --safetensors, --config, --tokenizer.")

    t0 = time.perf_counter()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    i8_enc = parse_int_list(args.i8_enc_layers)
    i8_dec = parse_int_list(args.i8_dec_layers)

    enc_cfg = cfg["encoder_config"]
    dec_cfg = cfg["decoder_config"]
    n_enc = int(enc_cfg["num_hidden_layers"])
    n_dec = int(dec_cfg["num_hidden_layers"])

    toc: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    cur_off = 0

    def append_bytes(b: bytes) -> tuple[int, int]:
        nonlocal cur_off
        pad = (-cur_off) & 63
        if pad:
            chunks.append(b"\x00" * pad)
            cur_off += pad
        off = cur_off
        chunks.append(b)
        cur_off += len(b)
        return off, len(b)

    def add_raw(name: str, arr: np.ndarray, fmt: str) -> None:
        arr_c = np.ascontiguousarray(arr)
        off, nb = append_bytes(arr_c.tobytes())
        toc.append({
            "name": name,
            "fmt": fmt,
            "shape": list(arr_c.shape),
            "dtype": str(arr_c.dtype),
            "offset": off,
            "nbytes": nb,
        })

    n_u4 = n_i8 = n_raw = 0
    gptq_gains_db: list[float] = []
    gptq_rhos: list[float] = []

    def add_quant(
        name: str,
        w_f32: np.ndarray,
        use_i8: bool,
        chol_pack: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        return_hat: bool = False,
    ) -> np.ndarray | None:
        nonlocal n_u4, n_i8
        R, C = w_f32.shape
        w_hat: np.ndarray | None = None
        if use_i8:
            wb, sb = quantize_i8_g64(w_f32)
            fmt, bits = "sph3_i8_fp16", 8
            n_i8 += 1
            if return_hat:
                w_hat = dequant_i8_g64(wb, sb, R, C)
        elif chol_pack is not None:
            wb, sb, w_hat, gain_db, rho_b = quantize_u4_s63_g64_gptq(w_f32, chol_pack, als_iters=args.als_iters)
            gptq_gains_db.append(gain_db)
            gptq_rhos.append(rho_b)
            fmt, bits = "sph3_u4_fp16", 4
            n_u4 += 1
        else:
            wb, sb = quantize_u4_s63_g64(w_f32, als_iters=args.als_iters)
            fmt, bits = "sph3_u4_fp16", 4
            n_u4 += 1
            if return_hat:
                w_hat = dequant_u4_s63_g64(wb, sb, R, C)
        ow, lw = append_bytes(wb)
        os_, ls = append_bytes(sb)
        toc.append({
            "name": name,
            "fmt": fmt,
            "bits": bits,
            "stored_shape": [int(R), int(C)],
            "q_axis": 1,
            "fwht_axis": 1,
            "scale_group": 64,
            "off_w": ow,
            "len_w": lw,
            "off_sc": os_,
            "len_sc": ls,
        })
        return w_hat if return_hat else None

    dec_start_cfg = cfg.get("decoder_start_token_id")
    vocab_bytes = extract_compact_vocab(
        Path(args.tokenizer),
        decoder_start_id=int(dec_start_cfg) if dec_start_cfg is not None else None,
    )
    vocab_payload = json.loads(vocab_bytes.decode("utf-8"))

    # Optional MLX acceleration for streaming attention/conv forward pass during --h64-gptq
    _mx = _mx_nn = None
    if args.h64_gptq:
        try:
            import mlx.core as _mx_mod
            import mlx.nn as _mx_nn_mod
            _mx_mod.set_cache_limit(512 * 1024 * 1024)
            _mx, _mx_nn = _mx_mod, _mx_nn_mod
        except Exception:
            _mx = _mx_nn = None

    with SafeTensorsMMap(args.safetensors) as f:
        # 1. Preprocessor mel filterbank & Hann window in exact FP32 (matching CohereAsrFeatureExtractor;
        #    model.safetensors stores them in BF16 which introduces up to 0.41-sigma log-mel drift).
        fb = _slaney_mel_fb_f32(16000, 512, int(enc_cfg.get("num_mel_bins", 128)))
        win = np.hanning(400).astype(np.float32)  # exact torch.hann_window(400, periodic=False)
        add_raw("featurizer.fb", fb, "raw_fp32")
        add_raw("featurizer.window", win, "raw_fp32")
        n_raw += 2

        # 2. Encoder Conv2d Subsampler (pre_encode)
        pre_convs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for ci in (0, 2, 3, 5, 6):
            cw = load_tensor_f32(f, f"encoder.pre_encode.conv.{ci}.weight")
            cb = load_tensor_f32(f, f"encoder.pre_encode.conv.{ci}.bias")
            add_raw(f"enc.pre.conv.{ci}.w", cw.astype(np.float16), "raw_fp16")
            add_raw(f"enc.pre.conv.{ci}.b", cb, "raw_fp32")
            n_raw += 2
            if args.h64_gptq:
                pre_convs[ci] = (cw, cb)
        # pre_encode.out: [enc_h, 4096] -> protect in INT8 (anchor projection)
        w_pre_out = load_tensor_f32(f, "encoder.pre_encode.out.weight")
        b_pre_out = load_tensor_f32(f, "encoder.pre_encode.out.bias")
        w_pre_out_hat = add_quant("enc.pre.out.w", w_pre_out, use_i8=True, return_hat=args.gptq_sequential)
        add_raw("enc.pre.out.b", b_pre_out, "raw_fp32")
        n_raw += 1

        if not args.h64_gptq:
            # 3. Data-free Conformer Encoder Blocks
            for li in range(n_enc):
                p = f"encoder.layers.{li}"
                use_i8 = li in i8_enc
                for nk, sk in (
                    ("norm_ff1", "norm_feed_forward1.weight"),
                    ("norm_attn", "norm_self_att.weight"),
                    ("norm_conv", "norm_conv.weight"),
                    ("norm_ff2", "norm_feed_forward2.weight"),
                    ("q_norm", "self_attn.q_norm.weight"),
                    ("k_norm", "self_attn.k_norm.weight"),
                ):
                    add_raw(f"enc.{li}.{nk}", load_tensor_f32(f, f"{p}.{sk}"), "raw_fp32")
                    n_raw += 1

                for ffi in (1, 2):
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        add_quant(f"enc.{li}.ff{ffi}.{proj}.w", load_tensor_f32(f, f"{p}.feed_forward{ffi}.{proj}.weight"), use_i8=(use_i8 or (args.i8_down_proj and proj == "down_proj")))
                        add_raw(f"enc.{li}.ff{ffi}.{proj}.b", load_tensor_f32(f, f"{p}.feed_forward{ffi}.{proj}.bias"), "raw_fp32")
                        n_raw += 1

                for sk, dk in (("linear_q", "q"), ("linear_k", "k"), ("linear_v", "v"), ("linear_out", "o")):
                    add_quant(f"enc.{li}.attn.{dk}.w", load_tensor_f32(f, f"{p}.self_attn.{sk}.weight"), use_i8=use_i8)
                add_raw(f"enc.{li}.attn.o.b", load_tensor_f32(f, f"{p}.self_attn.linear_out.bias"), "raw_fp32")
                n_raw += 1

                pw1 = load_tensor_f32(f, f"{p}.conv.pointwise_conv1.weight").squeeze(-1)
                add_quant(f"enc.{li}.conv.pw1.w", pw1, use_i8=use_i8)
                add_raw(f"enc.{li}.conv.pw1.b", load_tensor_f32(f, f"{p}.conv.pointwise_conv1.bias"), "raw_fp32")

                dw_w = load_tensor_f32(f, f"{p}.conv.depthwise_conv.weight").reshape(-1, int(enc_cfg["conv_kernel_size"])).astype(np.float64)
                dw_b = load_tensor_f32(f, f"{p}.conv.depthwise_conv.bias").astype(np.float64)
                bn_w = load_tensor_f32(f, f"{p}.conv.batch_norm.weight").astype(np.float64)
                bn_b = load_tensor_f32(f, f"{p}.conv.batch_norm.bias").astype(np.float64)
                bn_m = load_tensor_f32(f, f"{p}.conv.batch_norm.running_mean").astype(np.float64)
                bn_v = load_tensor_f32(f, f"{p}.conv.batch_norm.running_var").astype(np.float64)
                scale = bn_w / np.sqrt(bn_v + 1e-5)
                dw_w_folded = (dw_w * scale[:, None]).astype(np.float16)
                dw_b_folded = ((dw_b - bn_m) * scale + bn_b).astype(np.float32)
                add_raw(f"enc.{li}.conv.dw.w", dw_w_folded, "raw_fp16")
                add_raw(f"enc.{li}.conv.dw.b", dw_b_folded, "raw_fp32")

                pw2 = load_tensor_f32(f, f"{p}.conv.pointwise_conv2.weight").squeeze(-1)
                add_quant(f"enc.{li}.conv.pw2.w", pw2, use_i8=(use_i8 or args.i8_pw2))
                add_raw(f"enc.{li}.conv.pw2.b", load_tensor_f32(f, f"{p}.conv.pointwise_conv2.bias"), "raw_fp32")
                n_raw += 4

                if (li + 1) % 8 == 0 or li == n_enc - 1:
                    print(f"[ENC] packed {li + 1}/{n_enc} layers ({cur_off / 1e6:.1f} MB, {time.perf_counter() - t0:.1f}s)", flush=True)

            add_raw("enc.final_norm", load_tensor_f32(f, "encoder.final_norm.weight"), "raw_fp32")
            n_raw += 1
            add_quant("dec.encoder_bridge.w", load_tensor_f32(f, "transf_decoder._decoder.encoder_bridge.weight"), use_i8=True)

            emb_f32 = load_tensor_f32(f, "transf_decoder._decoder.embedding.token_embedding.weight")
            if args.embed_fmt == "fp16":
                add_raw("dec.embed_tokens", emb_f32.astype(np.float16), "raw_fp16")
                n_raw += 1
            elif args.embed_fmt == "i8":
                add_quant("dec.embed_tokens", emb_f32, use_i8=True)
            else:
                add_quant("dec.embed_tokens", emb_f32, use_i8=False)

            for li in range(n_dec):
                p = f"transf_decoder._decoder.layers.{li}"
                use_i8 = li in i8_dec
                for nk, sk in (
                    ("self_norm", "self_norm.weight"),
                    ("cross_norm", "cross_norm.weight"),
                    ("ffn_norm", "ffn_norm.weight"),
                    ("sa.q_norm", "self_attention.q_norm.weight"),
                    ("sa.k_norm", "self_attention.k_norm.weight"),
                    ("ca.q_norm", "cross_attention.q_norm.weight"),
                    ("ca.k_norm", "cross_attention.k_norm.weight"),
                ):
                    add_raw(f"dec.{li}.{nk}", load_tensor_f32(f, f"{p}.{sk}"), "raw_fp32")
                    n_raw += 1

                for dk in ("q", "k", "v", "o"):
                    add_quant(f"dec.{li}.sa.{dk}.w", load_tensor_f32(f, f"{p}.self_attention.{dk}_proj.weight"), use_i8=use_i8)
                    add_quant(f"dec.{li}.ca.{dk}.w", load_tensor_f32(f, f"{p}.cross_attention.{dk}_proj.weight"), use_i8=use_i8)

                for proj in ("gate_proj", "up_proj", "down_proj"):
                    add_quant(f"dec.{li}.ffn.{proj}.w", load_tensor_f32(f, f"{p}.ffn.{proj}.weight"), use_i8=use_i8)

            add_raw("dec.final_norm", load_tensor_f32(f, "transf_decoder._decoder.final_norm.weight"), "raw_fp32")
            n_raw += 1
        else:
            # Streaming layer-by-layer H64-GPTQ (default: pure 16-bit BF16 stream, zero cascading error!)
            eps = float(enc_cfg["rms_norm_eps"])
            ff_scale = float(enc_cfg.get("feed_forward_residual_scale", 0.5))
            enc_h = int(enc_cfg["hidden_size"])
            enc_heads = int(enc_cfg["num_attention_heads"])
            enc_hd = enc_h // enc_heads
            conv_k = int(enc_cfg["conv_kernel_size"])
            sub_ch = int(enc_cfg.get("subsampling_conv_channels", 256))
            dec_h = int(dec_cfg["hidden_size"])
            dec_heads = int(dec_cfg["num_attention_heads"])
            dec_kv_heads = int(dec_cfg["num_key_value_heads"])
            dec_hd = int(dec_cfg["head_dim"])
            stream_mode = "sequential" if args.gptq_sequential else "pure_bf16"
            print(
                f"[H64-GPTQ] stream={stream_mode} | damp={args.gptq_damp} damp_down={args.gptq_damp_down} "
                f"diag_mix={args.gptq_diag_mix} | accel={'mlx' if _mx is not None else 'numpy'}",
                flush=True,
            )

            calib = _load_or_build_gptq_calibration(
                n_en=args.gptq_n_en,
                per_lang_fleurs=args.gptq_n_fleurs,
                calib_cache=args.gptq_calib_cache,
                calib_dir=args.gptq_calib_dir,
            )
            win512 = np.zeros(512, dtype=np.float32)
            win512[56:456] = win

            def _conv2d_np(x_nhwc: np.ndarray, w_oihw: np.ndarray, b: np.ndarray, stride: int, pad: int, groups: int) -> np.ndarray:
                _, hi, wi, ci = x_nhwc.shape
                co, c_in_g, kh, kw = w_oihw.shape
                xp = np.pad(x_nhwc, ((0, 0), (pad, pad), (pad, pad), (0, 0))) if pad > 0 else x_nhwc
                ho = (hi + 2 * pad - kh) // stride + 1
                wo = (wi + 2 * pad - kw) // stride + 1
                out = np.zeros((1, ho, wo, co), dtype=np.float32)
                if groups == 1 and kh == 1 and kw == 1:
                    out = np.tensordot(xp[:, ::stride, ::stride, :], w_oihw[:, :, 0, 0], axes=([-1], [1]))
                elif groups == ci and c_in_g == 1:
                    for oy in range(ho):
                        for ox in range(wo):
                            patch = xp[0, oy * stride : oy * stride + kh, ox * stride : ox * stride + kw, :]
                            out[0, oy, ox, :] = np.sum(patch * w_oihw[:, 0].transpose(1, 2, 0), axis=(0, 1))
                else:
                    w_flat = w_oihw.transpose(2, 3, 1, 0).reshape(-1, co)
                    for oy in range(ho):
                        for ox in range(wo):
                            patch = xp[0, oy * stride : oy * stride + kh, ox * stride : ox * stride + kw, :].reshape(-1)
                            out[0, oy, ox, :] = patch @ w_flat
                return out + b.reshape(1, 1, 1, -1)

            w_pre_prop = w_pre_out_hat if (args.gptq_sequential and w_pre_out_hat is not None) else w_pre_out
            xs: list[np.ndarray] = []
            dec_seqs: list[list[int]] = []
            if _mx is not None:
                c0w = _mx.array(pre_convs[0][0].transpose(0, 2, 3, 1).astype(np.float16)); c0b = _mx.array(pre_convs[0][1].astype(np.float16))
                c2w = _mx.array(pre_convs[2][0].transpose(0, 2, 3, 1).astype(np.float16)); c2b = _mx.array(pre_convs[2][1].astype(np.float16))
                c3w = _mx.array(pre_convs[3][0].transpose(0, 2, 3, 1).astype(np.float16)); c3b = _mx.array(pre_convs[3][1].astype(np.float16))
                c5w = _mx.array(pre_convs[5][0].transpose(0, 2, 3, 1).astype(np.float16)); c5b = _mx.array(pre_convs[5][1].astype(np.float16))
                c6w = _mx.array(pre_convs[6][0].transpose(0, 2, 3, 1).astype(np.float16)); c6b = _mx.array(pre_convs[6][1].astype(np.float16))

            for lang, wav, txt in calib:
                mel_np = _extract_mel_f32(wav, fb, win512)
                if _mx is not None:
                    h = _mx.array(mel_np.astype(np.float16))[None, :, :, None]
                    h = _mx_nn.silu(_mx.conv2d(h, c0w, stride=2, padding=1) + c0b)
                    h = _mx.conv2d(h, c2w, stride=2, padding=1, groups=sub_ch) + c2b
                    h = _mx_nn.silu(_mx.conv2d(h, c3w, stride=1, padding=0) + c3b)
                    h = _mx.conv2d(h, c5w, stride=2, padding=1, groups=sub_ch) + c5b
                    h = _mx_nn.silu(_mx.conv2d(h, c6w, stride=1, padding=0) + c6b)
                    t3 = h.shape[1]
                    h_flat = np.asarray(h.transpose(0, 1, 3, 2).reshape(t3, -1), dtype=np.float32)
                else:
                    h = mel_np[None, :, :, None]
                    h = _silu_np(_conv2d_np(h, pre_convs[0][0], pre_convs[0][1], 2, 1, 1))
                    h = _conv2d_np(h, pre_convs[2][0], pre_convs[2][1], 2, 1, sub_ch)
                    h = _silu_np(_conv2d_np(h, pre_convs[3][0], pre_convs[3][1], 1, 0, 1))
                    h = _conv2d_np(h, pre_convs[5][0], pre_convs[5][1], 2, 1, sub_ch)
                    h = _silu_np(_conv2d_np(h, pre_convs[6][0], pre_convs[6][1], 1, 0, 1))
                    t3 = h.shape[1]
                    h_flat = h.transpose(0, 1, 3, 2).reshape(t3, -1)
                xs.append((h_flat @ w_pre_prop.T + b_pre_out).astype(np.float32))
                dec_seqs.append(_encode_sp_greedy(txt, vocab_payload, lang, mode=("verbatim" if lang == "en" else "clean"), pnc=True))
            del pre_convs, w_pre_out, w_pre_out_hat
            if _mx is not None:
                del c0w, c0b, c2w, c2b, c3w, c3b, c5w, c5b, c6w, c6b
                _mx.clear_cache()

            enc_cos_np, enc_sin_np = _build_rope_np(2048, enc_hd, float(enc_cfg["rope_parameters"]["rope_theta"]))
            dec_cos_np, dec_sin_np = _build_rope_np(1024, dec_hd, float(dec_cfg["rope_parameters"]["rope_theta"]))
            if _mx is not None:
                enc_cos_mx, enc_sin_mx = _mx.array(enc_cos_np.astype(np.float16)), _mx.array(enc_sin_np.astype(np.float16))
                dec_cos_mx, dec_sin_mx = _mx.array(dec_cos_np.astype(np.float16)), _mx.array(dec_sin_np.astype(np.float16))

                def _apply_rope_mx(x_m: Any, cos_m: Any, sin_m: Any) -> Any:
                    half = x_m.shape[-1] // 2
                    rot = _mx.concatenate([-x_m[..., half:], x_m[..., :half]], axis=-1)
                    return x_m * cos_m[None, None, :, :] + rot * sin_m[None, None, :, :]

            print(
                f"[H64-GPTQ INIT] {sum(x.shape[0] for x in xs)} encoder frames & {sum(len(s) for s in dec_seqs)} decoder tokens across {len(xs)} clips.",
                flush=True,
            )

            enc_scale = 1.0 / math.sqrt(enc_hd)
            for li in range(n_enc):
                tl = time.perf_counter()
                p = f"encoder.layers.{li}"
                use_i8 = li in i8_enc
                g0 = len(gptq_gains_db)

                norms: dict[str, np.ndarray] = {}
                for nk, sk in (
                    ("norm_ff1", "norm_feed_forward1.weight"),
                    ("norm_attn", "norm_self_att.weight"),
                    ("norm_conv", "norm_conv.weight"),
                    ("norm_ff2", "norm_feed_forward2.weight"),
                    ("q_norm", "self_attn.q_norm.weight"),
                    ("k_norm", "self_attn.k_norm.weight"),
                ):
                    nw = load_tensor_f32(f, f"{p}.{sk}")
                    norms[nk] = nw
                    add_raw(f"enc.{li}.{nk}", nw, "raw_fp32")
                    n_raw += 1

                # (a) FFN1
                us_ff1 = [_rms_norm_np(x, norms["norm_ff1"], eps) for x in xs]
                ch_ff1 = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_ff1), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wg1_raw = load_tensor_f32(f, f"{p}.feed_forward1.gate_proj.weight")
                wg1_hat = add_quant(f"enc.{li}.ff1.gate_proj.w", wg1_raw, use_i8, ch_ff1, return_hat=args.gptq_sequential)
                bg1 = load_tensor_f32(f, f"{p}.feed_forward1.gate_proj.bias"); add_raw(f"enc.{li}.ff1.gate_proj.b", bg1, "raw_fp32")
                wu1_raw = load_tensor_f32(f, f"{p}.feed_forward1.up_proj.weight")
                wu1_hat = add_quant(f"enc.{li}.ff1.up_proj.w", wu1_raw, use_i8, ch_ff1, return_hat=args.gptq_sequential)
                bu1 = load_tensor_f32(f, f"{p}.feed_forward1.up_proj.bias"); add_raw(f"enc.{li}.ff1.up_proj.b", bu1, "raw_fp32")
                wg1_p = wg1_hat if (args.gptq_sequential and wg1_hat is not None) else wg1_raw
                wu1_p = wu1_hat if (args.gptq_sequential and wu1_hat is not None) else wu1_raw
                gu1 = [_silu_np(u @ wg1_p.T + bg1) * (u @ wu1_p.T + bu1) for u in us_ff1]

                d1_i8 = use_i8 or args.i8_down_proj
                ch_d1 = None if d1_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(gu1), damp=args.gptq_damp_down, diag_mix=args.gptq_diag_mix)
                wd1_raw = load_tensor_f32(f, f"{p}.feed_forward1.down_proj.weight")
                wd1_hat = add_quant(f"enc.{li}.ff1.down_proj.w", wd1_raw, d1_i8, ch_d1, return_hat=args.gptq_sequential)
                bd1 = load_tensor_f32(f, f"{p}.feed_forward1.down_proj.bias"); add_raw(f"enc.{li}.ff1.down_proj.b", bd1, "raw_fp32")
                wd1_p = wd1_hat if (args.gptq_sequential and wd1_hat is not None) else wd1_raw
                xs = [x + ff_scale * (g @ wd1_p.T + bd1) for x, g in zip(xs, gu1)]
                n_raw += 3
                del us_ff1, gu1, ch_ff1, ch_d1, wg1_raw, wu1_raw, wd1_raw

                # (b) Bidirectional Self-Attention
                us_at = [_rms_norm_np(x, norms["norm_attn"], eps) for x in xs]
                ch_qkv = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_at), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wq_raw = load_tensor_f32(f, f"{p}.self_attn.linear_q.weight")
                wk_raw = load_tensor_f32(f, f"{p}.self_attn.linear_k.weight")
                wv_raw = load_tensor_f32(f, f"{p}.self_attn.linear_v.weight")
                wq_hat = add_quant(f"enc.{li}.attn.q.w", wq_raw, use_i8, ch_qkv, return_hat=args.gptq_sequential)
                wk_hat = add_quant(f"enc.{li}.attn.k.w", wk_raw, use_i8, ch_qkv, return_hat=args.gptq_sequential)
                wv_hat = add_quant(f"enc.{li}.attn.v.w", wv_raw, use_i8, ch_qkv, return_hat=args.gptq_sequential)
                wq_p = wq_hat if (args.gptq_sequential and wq_hat is not None) else wq_raw
                wk_p = wk_hat if (args.gptq_sequential and wk_hat is not None) else wk_raw
                wv_p = wv_hat if (args.gptq_sequential and wv_hat is not None) else wv_raw

                att_outs: list[np.ndarray] = []
                if _mx is not None:
                    qn_m, kn_m = _mx.array(norms["q_norm"], dtype=_mx.float16), _mx.array(norms["k_norm"], dtype=_mx.float16)
                    wq_m, wk_m, wv_m = _mx.array(wq_p.astype(np.float16)), _mx.array(wk_p.astype(np.float16)), _mx.array(wv_p.astype(np.float16))
                    for u in us_at:
                        t3 = u.shape[0]
                        um = _mx.array(u.astype(np.float16))
                        q = _apply_rope_mx(_mx.fast.rms_norm((um @ wq_m.T).reshape(1, t3, enc_heads, enc_hd), qn_m, eps).transpose(0, 2, 1, 3), enc_cos_mx[:t3], enc_sin_mx[:t3])
                        k = _apply_rope_mx(_mx.fast.rms_norm((um @ wk_m.T).reshape(1, t3, enc_heads, enc_hd), kn_m, eps).transpose(0, 2, 1, 3), enc_cos_mx[:t3], enc_sin_mx[:t3])
                        v = (um @ wv_m.T).reshape(1, t3, enc_heads, enc_hd).transpose(0, 2, 1, 3)
                        ao = _mx.fast.scaled_dot_product_attention(q, k, v, scale=enc_scale).transpose(0, 2, 1, 3).reshape(t3, enc_h)
                        att_outs.append(np.asarray(ao, dtype=np.float32))
                    del wq_m, wk_m, wv_m, qn_m, kn_m
                    _mx.clear_cache()
                else:
                    for u in us_at:
                        t3 = u.shape[0]
                        q = _apply_rope_np(_rms_norm_np((u @ wq_p.T).reshape(t3, enc_heads, enc_hd), norms["q_norm"], eps).transpose(1, 0, 2), enc_cos_np[:t3], enc_sin_np[:t3])
                        k = _apply_rope_np(_rms_norm_np((u @ wk_p.T).reshape(t3, enc_heads, enc_hd), norms["k_norm"], eps).transpose(1, 0, 2), enc_cos_np[:t3], enc_sin_np[:t3])
                        v = (u @ wv_p.T).reshape(t3, enc_heads, enc_hd).transpose(1, 0, 2)
                        sc = np.matmul(q, k.transpose(0, 2, 1)) * enc_scale
                        sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
                        sc /= sc.sum(axis=-1, keepdims=True)
                        att_outs.append(np.matmul(sc, v).transpose(1, 0, 2).reshape(t3, enc_h).astype(np.float32))

                ch_ao = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(att_outs), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wo_raw = load_tensor_f32(f, f"{p}.self_attn.linear_out.weight")
                wo_hat = add_quant(f"enc.{li}.attn.o.w", wo_raw, use_i8, ch_ao, return_hat=args.gptq_sequential)
                bo = load_tensor_f32(f, f"{p}.self_attn.linear_out.bias"); add_raw(f"enc.{li}.attn.o.b", bo, "raw_fp32")
                wo_p = wo_hat if (args.gptq_sequential and wo_hat is not None) else wo_raw
                xs = [x + (ao @ wo_p.T + bo) for x, ao in zip(xs, att_outs)]
                n_raw += 1
                del us_at, att_outs, ch_qkv, ch_ao, wq_raw, wk_raw, wv_raw, wo_raw

                # (c) Conformer ConvModule (pw1 -> GLU -> folded depthwise Conv1d -> SiLU -> pw2)
                us_cv = [_rms_norm_np(x, norms["norm_conv"], eps) for x in xs]
                ch_pw1 = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_cv), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wpw1_raw = load_tensor_f32(f, f"{p}.conv.pointwise_conv1.weight").squeeze(-1)
                wpw1_hat = add_quant(f"enc.{li}.conv.pw1.w", wpw1_raw, use_i8, ch_pw1, return_hat=args.gptq_sequential)
                bpw1 = load_tensor_f32(f, f"{p}.conv.pointwise_conv1.bias"); add_raw(f"enc.{li}.conv.pw1.b", bpw1, "raw_fp32")
                wpw1_p = wpw1_hat if (args.gptq_sequential and wpw1_hat is not None) else wpw1_raw

                dw_w = load_tensor_f32(f, f"{p}.conv.depthwise_conv.weight").reshape(-1, conv_k).astype(np.float64)
                dw_b = load_tensor_f32(f, f"{p}.conv.depthwise_conv.bias").astype(np.float64)
                bn_w = load_tensor_f32(f, f"{p}.conv.batch_norm.weight").astype(np.float64)
                bn_b = load_tensor_f32(f, f"{p}.conv.batch_norm.bias").astype(np.float64)
                bn_m = load_tensor_f32(f, f"{p}.conv.batch_norm.running_mean").astype(np.float64)
                bn_v = load_tensor_f32(f, f"{p}.conv.batch_norm.running_var").astype(np.float64)
                sc_bn = bn_w / np.sqrt(bn_v + 1e-5)
                dw_w_folded = (dw_w * sc_bn[:, None]).astype(np.float16)
                dw_b_folded = ((dw_b - bn_m) * sc_bn + bn_b).astype(np.float32)
                add_raw(f"enc.{li}.conv.dw.w", dw_w_folded, "raw_fp16")
                add_raw(f"enc.{li}.conv.dw.b", dw_b_folded, "raw_fp32")

                dw_outs: list[np.ndarray] = []
                pad_dw = conv_k // 2
                if _mx is not None:
                    dw_mw = _mx.array(dw_w_folded.reshape(enc_h, conv_k, 1), dtype=_mx.float16)
                    dw_mb = _mx.array(dw_b_folded, dtype=_mx.float16)
                    for u in us_cv:
                        pw = u @ wpw1_p.T + bpw1
                        glu = pw[:, :enc_h] * (1.0 / (1.0 + np.exp(-np.clip(pw[:, enc_h:], -40.0, 40.0))))
                        dwo = _mx_nn.silu(_mx.conv1d(_mx.array(glu.astype(np.float16))[None, :, :], dw_mw, stride=1, padding=pad_dw, groups=enc_h)[0] + dw_mb)
                        dw_outs.append(np.asarray(dwo, dtype=np.float32))
                    del dw_mw, dw_mb
                    _mx.clear_cache()
                else:
                    dw_wf32 = dw_w_folded.astype(np.float32)
                    for u in us_cv:
                        pw = u @ wpw1_p.T + bpw1
                        glu = pw[:, :enc_h] * (1.0 / (1.0 + np.exp(-np.clip(pw[:, enc_h:], -40.0, 40.0))))
                        gp = np.pad(glu, ((pad_dw, pad_dw), (0, 0)))
                        acc = np.zeros_like(glu)
                        for k_i in range(conv_k):
                            acc += gp[k_i : k_i + glu.shape[0]] * dw_wf32[:, k_i][None, :]
                        dw_outs.append(_silu_np(acc + dw_b_folded[None, :]))

                pw2_i8 = use_i8 or args.i8_pw2
                ch_pw2 = None if pw2_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(dw_outs), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wpw2_raw = load_tensor_f32(f, f"{p}.conv.pointwise_conv2.weight").squeeze(-1)
                wpw2_hat = add_quant(f"enc.{li}.conv.pw2.w", wpw2_raw, pw2_i8, ch_pw2, return_hat=args.gptq_sequential)
                bpw2 = load_tensor_f32(f, f"{p}.conv.pointwise_conv2.bias"); add_raw(f"enc.{li}.conv.pw2.b", bpw2, "raw_fp32")
                wpw2_p = wpw2_hat if (args.gptq_sequential and wpw2_hat is not None) else wpw2_raw
                xs = [x + (dwo @ wpw2_p.T + bpw2) for x, dwo in zip(xs, dw_outs)]
                n_raw += 4
                del us_cv, dw_outs, ch_pw1, ch_pw2, wpw1_raw, wpw2_raw

                # (d) FFN2
                us_ff2 = [_rms_norm_np(x, norms["norm_ff2"], eps) for x in xs]
                ch_ff2 = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_ff2), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wg2_raw = load_tensor_f32(f, f"{p}.feed_forward2.gate_proj.weight")
                wg2_hat = add_quant(f"enc.{li}.ff2.gate_proj.w", wg2_raw, use_i8, ch_ff2, return_hat=args.gptq_sequential)
                bg2 = load_tensor_f32(f, f"{p}.feed_forward2.gate_proj.bias"); add_raw(f"enc.{li}.ff2.gate_proj.b", bg2, "raw_fp32")
                wu2_raw = load_tensor_f32(f, f"{p}.feed_forward2.up_proj.weight")
                wu2_hat = add_quant(f"enc.{li}.ff2.up_proj.w", wu2_raw, use_i8, ch_ff2, return_hat=args.gptq_sequential)
                bu2 = load_tensor_f32(f, f"{p}.feed_forward2.up_proj.bias"); add_raw(f"enc.{li}.ff2.up_proj.b", bu2, "raw_fp32")
                wg2_p = wg2_hat if (args.gptq_sequential and wg2_hat is not None) else wg2_raw
                wu2_p = wu2_hat if (args.gptq_sequential and wu2_hat is not None) else wu2_raw
                gu2 = [_silu_np(u @ wg2_p.T + bg2) * (u @ wu2_p.T + bu2) for u in us_ff2]

                d2_i8 = use_i8 or args.i8_down_proj
                ch_d2 = None if d2_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(gu2), damp=args.gptq_damp_down, diag_mix=args.gptq_diag_mix)
                wd2_raw = load_tensor_f32(f, f"{p}.feed_forward2.down_proj.weight")
                wd2_hat = add_quant(f"enc.{li}.ff2.down_proj.w", wd2_raw, d2_i8, ch_d2, return_hat=args.gptq_sequential)
                bd2 = load_tensor_f32(f, f"{p}.feed_forward2.down_proj.bias"); add_raw(f"enc.{li}.ff2.down_proj.b", bd2, "raw_fp32")
                wd2_p = wd2_hat if (args.gptq_sequential and wd2_hat is not None) else wd2_raw
                xs = [x + ff_scale * (g @ wd2_p.T + bd2) for x, g in zip(xs, gu2)]
                n_raw += 3
                del us_ff2, gu2, ch_ff2, ch_d2, wg2_raw, wu2_raw, wd2_raw

                lg, lr = gptq_gains_db[g0:], gptq_rhos[g0:]
                if (li + 1) % 4 == 0 or li in (0, 6, 7, n_enc - 3, n_enc - 1):
                    print(
                        f"[ENC L{li:02d}/{n_enc-1}] gain=+{float(np.mean(lg)) if lg else 0.0:.2f} dB "
                        f"(max=+{float(np.max(lg)) if lg else 0.0:.2f} dB) | rho={float(np.mean(lr)) if lr else 1.0:.3f} "
                        f"(max={float(np.max(lr)) if lr else 1.0:.3f}) | {time.perf_counter()-tl:.1f}s ({cur_off/1e6:.0f} MB)",
                        flush=True,
                    )

            fn_w = load_tensor_f32(f, "encoder.final_norm.weight")
            add_raw("enc.final_norm", fn_w, "raw_fp32")
            n_raw += 1
            w_br_raw = load_tensor_f32(f, "transf_decoder._decoder.encoder_bridge.weight")
            w_br_hat = add_quant("dec.encoder_bridge.w", w_br_raw, use_i8=True, return_hat=args.gptq_sequential)
            w_br_p = w_br_hat if (args.gptq_sequential and w_br_hat is not None) else w_br_raw
            enc_projs = [_rms_norm_np(x, fn_w, eps) @ w_br_p.T for x in xs]
            del xs, w_br_raw, w_br_hat

            emb_f32 = load_tensor_f32(f, "transf_decoder._decoder.embedding.token_embedding.weight")
            if args.embed_fmt == "fp16":
                add_raw("dec.embed_tokens", emb_f32.astype(np.float16), "raw_fp16")
                n_raw += 1
                emb_p = emb_f32
            elif args.embed_fmt == "i8":
                emb_hat = add_quant("dec.embed_tokens", emb_f32, use_i8=True, return_hat=args.gptq_sequential)
                emb_p = emb_hat if (args.gptq_sequential and emb_hat is not None) else emb_f32
            else:
                emb_hat = add_quant("dec.embed_tokens", emb_f32, use_i8=False, return_hat=args.gptq_sequential)
                emb_p = emb_hat if (args.gptq_sequential and emb_hat is not None) else emb_f32

            dxs = [emb_p[np.array(seq, dtype=np.int32)] for seq in dec_seqs]
            del emb_f32, emb_p
            ch_ca_kv_shared = prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(enc_projs), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
            dec_scale = 1.0 / math.sqrt(dec_hd)
            gqa_rep = dec_heads // dec_kv_heads

            for li in range(n_dec):
                tl = time.perf_counter()
                p = f"transf_decoder._decoder.layers.{li}"
                use_i8 = li in i8_dec
                g0 = len(gptq_gains_db)
                dnorms: dict[str, np.ndarray] = {}
                for nk, sk in (
                    ("self_norm", "self_norm.weight"),
                    ("cross_norm", "cross_norm.weight"),
                    ("ffn_norm", "ffn_norm.weight"),
                    ("sa.q_norm", "self_attention.q_norm.weight"),
                    ("sa.k_norm", "self_attention.k_norm.weight"),
                    ("ca.q_norm", "cross_attention.q_norm.weight"),
                    ("ca.k_norm", "cross_attention.k_norm.weight"),
                ):
                    nw = load_tensor_f32(f, f"{p}.{sk}")
                    dnorms[nk] = nw
                    add_raw(f"dec.{li}.{nk}", nw, "raw_fp32")
                    n_raw += 1

                # (a) Causal Self-Attention
                us_sa = [_rms_norm_np(x, dnorms["self_norm"], eps) for x in dxs]
                ch_sa_qkv = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_sa), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wsq_r = load_tensor_f32(f, f"{p}.self_attention.q_proj.weight")
                wsk_r = load_tensor_f32(f, f"{p}.self_attention.k_proj.weight")
                wsv_r = load_tensor_f32(f, f"{p}.self_attention.v_proj.weight")
                wsq_h = add_quant(f"dec.{li}.sa.q.w", wsq_r, use_i8, ch_sa_qkv, return_hat=args.gptq_sequential)
                wsk_h = add_quant(f"dec.{li}.sa.k.w", wsk_r, use_i8, ch_sa_qkv, return_hat=args.gptq_sequential)
                wsv_h = add_quant(f"dec.{li}.sa.v.w", wsv_r, use_i8, ch_sa_qkv, return_hat=args.gptq_sequential)
                wsq_p = wsq_h if (args.gptq_sequential and wsq_h is not None) else wsq_r
                wsk_p = wsk_h if (args.gptq_sequential and wsk_h is not None) else wsk_r
                wsv_p = wsv_h if (args.gptq_sequential and wsv_h is not None) else wsv_r

                sa_outs: list[np.ndarray] = []
                if _mx is not None:
                    sqn, skn = _mx.array(dnorms["sa.q_norm"], dtype=_mx.float16), _mx.array(dnorms["sa.k_norm"], dtype=_mx.float16)
                    wsq_m, wsk_m, wsv_m = _mx.array(wsq_p.astype(np.float16)), _mx.array(wsk_p.astype(np.float16)), _mx.array(wsv_p.astype(np.float16))
                    for u in us_sa:
                        lsz = u.shape[0]
                        um = _mx.array(u.astype(np.float16))
                        q = _apply_rope_mx(_mx.fast.rms_norm((um @ wsq_m.T).reshape(1, lsz, dec_heads, dec_hd), sqn, eps).transpose(0, 2, 1, 3), dec_cos_mx[:lsz], dec_sin_mx[:lsz])
                        k = _apply_rope_mx(_mx.fast.rms_norm((um @ wsk_m.T).reshape(1, lsz, dec_kv_heads, dec_hd), skn, eps).transpose(0, 2, 1, 3), dec_cos_mx[:lsz], dec_sin_mx[:lsz])
                        v = (um @ wsv_m.T).reshape(1, lsz, dec_kv_heads, dec_hd).transpose(0, 2, 1, 3)
                        ao = _mx.fast.scaled_dot_product_attention(q, k, v, scale=dec_scale, mask="causal").transpose(0, 2, 1, 3).reshape(lsz, dec_h)
                        sa_outs.append(np.asarray(ao, dtype=np.float32))
                    del wsq_m, wsk_m, wsv_m, sqn, skn
                    _mx.clear_cache()
                else:
                    for u in us_sa:
                        lsz = u.shape[0]
                        q = _apply_rope_np(_rms_norm_np((u @ wsq_p.T).reshape(lsz, dec_heads, dec_hd), dnorms["sa.q_norm"], eps).transpose(1, 0, 2), dec_cos_np[:lsz], dec_sin_np[:lsz])
                        k = _apply_rope_np(_rms_norm_np((u @ wsk_p.T).reshape(lsz, dec_kv_heads, dec_hd), dnorms["sa.k_norm"], eps).transpose(1, 0, 2), dec_cos_np[:lsz], dec_sin_np[:lsz])
                        v = (u @ wsv_p.T).reshape(lsz, dec_kv_heads, dec_hd).transpose(1, 0, 2)
                        if gqa_rep > 1:
                            k = np.repeat(k, gqa_rep, axis=0)
                            v = np.repeat(v, gqa_rep, axis=0)
                        sc = np.matmul(q, k.transpose(0, 2, 1)) * dec_scale
                        mask = np.triu(np.full((lsz, lsz), -1e9, dtype=np.float32), k=1)
                        sc = sc + mask[None, :, :]
                        sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
                        sc /= sc.sum(axis=-1, keepdims=True)
                        sa_outs.append(np.matmul(sc, v).transpose(1, 0, 2).reshape(lsz, dec_h).astype(np.float32))

                ch_sa_o = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(sa_outs), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wso_r = load_tensor_f32(f, f"{p}.self_attention.o_proj.weight")
                wso_h = add_quant(f"dec.{li}.sa.o.w", wso_r, use_i8, ch_sa_o, return_hat=args.gptq_sequential)
                wso_p = wso_h if (args.gptq_sequential and wso_h is not None) else wso_r
                dxs = [x + (ao @ wso_p.T) for x, ao in zip(dxs, sa_outs)]
                del us_sa, sa_outs, ch_sa_qkv, ch_sa_o

                # (b) Cross-Attention
                us_ca = [_rms_norm_np(x, dnorms["cross_norm"], eps) for x in dxs]
                ch_ca_q = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_ca), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                ch_ca_kv = None if use_i8 else ch_ca_kv_shared
                wcq_r = load_tensor_f32(f, f"{p}.cross_attention.q_proj.weight")
                wck_r = load_tensor_f32(f, f"{p}.cross_attention.k_proj.weight")
                wcv_r = load_tensor_f32(f, f"{p}.cross_attention.v_proj.weight")
                wcq_h = add_quant(f"dec.{li}.ca.q.w", wcq_r, use_i8, ch_ca_q, return_hat=args.gptq_sequential)
                wck_h = add_quant(f"dec.{li}.ca.k.w", wck_r, use_i8, ch_ca_kv, return_hat=args.gptq_sequential)
                wcv_h = add_quant(f"dec.{li}.ca.v.w", wcv_r, use_i8, ch_ca_kv, return_hat=args.gptq_sequential)
                wcq_p = wcq_h if (args.gptq_sequential and wcq_h is not None) else wcq_r
                wck_p = wck_h if (args.gptq_sequential and wck_h is not None) else wck_r
                wcv_p = wcv_h if (args.gptq_sequential and wcv_h is not None) else wcv_r

                ca_outs: list[np.ndarray] = []
                if _mx is not None:
                    cqn, ckn = _mx.array(dnorms["ca.q_norm"], dtype=_mx.float16), _mx.array(dnorms["ca.k_norm"], dtype=_mx.float16)
                    wcq_m, wck_m, wcv_m = _mx.array(wcq_p.astype(np.float16)), _mx.array(wck_p.astype(np.float16)), _mx.array(wcv_p.astype(np.float16))
                    for u, ep in zip(us_ca, enc_projs):
                        lsz, t3 = u.shape[0], ep.shape[0]
                        um, em = _mx.array(u.astype(np.float16)), _mx.array(ep.astype(np.float16))
                        q = _mx.fast.rms_norm((um @ wcq_m.T).reshape(1, lsz, dec_heads, dec_hd), cqn, eps).transpose(0, 2, 1, 3)
                        ck = _mx.fast.rms_norm((em @ wck_m.T).reshape(1, t3, dec_heads, dec_hd), ckn, eps).transpose(0, 2, 1, 3)
                        cv = (em @ wcv_m.T).reshape(1, t3, dec_heads, dec_hd).transpose(0, 2, 1, 3)
                        co = _mx.fast.scaled_dot_product_attention(q, ck, cv, scale=dec_scale).transpose(0, 2, 1, 3).reshape(lsz, dec_h)
                        ca_outs.append(np.asarray(co, dtype=np.float32))
                    del wcq_m, wck_m, wcv_m, cqn, ckn
                    _mx.clear_cache()
                else:
                    for u, ep in zip(us_ca, enc_projs):
                        lsz, t3 = u.shape[0], ep.shape[0]
                        q = _rms_norm_np((u @ wcq_p.T).reshape(lsz, dec_heads, dec_hd), dnorms["ca.q_norm"], eps).transpose(1, 0, 2)
                        ck = _rms_norm_np((ep @ wck_p.T).reshape(t3, dec_heads, dec_hd), dnorms["ca.k_norm"], eps).transpose(1, 0, 2)
                        cv = (ep @ wcv_p.T).reshape(t3, dec_heads, dec_hd).transpose(1, 0, 2)
                        sc = np.matmul(q, ck.transpose(0, 2, 1)) * dec_scale
                        sc = np.exp(sc - sc.max(axis=-1, keepdims=True))
                        sc /= sc.sum(axis=-1, keepdims=True)
                        ca_outs.append(np.matmul(sc, cv).transpose(1, 0, 2).reshape(lsz, dec_h).astype(np.float32))

                ch_ca_o = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(ca_outs), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wco_r = load_tensor_f32(f, f"{p}.cross_attention.o_proj.weight")
                wco_h = add_quant(f"dec.{li}.ca.o.w", wco_r, use_i8, ch_ca_o, return_hat=args.gptq_sequential)
                wco_p = wco_h if (args.gptq_sequential and wco_h is not None) else wco_r
                dxs = [x + (co @ wco_p.T) for x, co in zip(dxs, ca_outs)]
                del us_ca, ca_outs, ch_ca_q, ch_ca_o

                # (c) Decoder SwiGLU FFN
                us_df = [_rms_norm_np(x, dnorms["ffn_norm"], eps) for x in dxs]
                ch_df_gu = None if use_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(us_df), damp=args.gptq_damp, diag_mix=args.gptq_diag_mix)
                wdg_r = load_tensor_f32(f, f"{p}.ffn.gate_proj.weight")
                wdu_r = load_tensor_f32(f, f"{p}.ffn.up_proj.weight")
                wdg_h = add_quant(f"dec.{li}.ffn.gate_proj.w", wdg_r, use_i8, ch_df_gu, return_hat=args.gptq_sequential)
                wdu_h = add_quant(f"dec.{li}.ffn.up_proj.w", wdu_r, use_i8, ch_df_gu, return_hat=args.gptq_sequential)
                wdg_p = wdg_h if (args.gptq_sequential and wdg_h is not None) else wdg_r
                wdu_p = wdu_h if (args.gptq_sequential and wdu_h is not None) else wdu_r
                dgu = [_silu_np(u @ wdg_p.T) * (u @ wdu_p.T) for u in us_df]

                dd_i8 = use_i8 or args.i8_down_proj
                ch_df_d = None if dd_i8 else prepare_cholesky_gptq_factor(compute_h_rot_from_arrays(dgu), damp=args.gptq_damp_down, diag_mix=args.gptq_diag_mix)
                wdd_r = load_tensor_f32(f, f"{p}.ffn.down_proj.weight")
                wdd_h = add_quant(f"dec.{li}.ffn.down_proj.w", wdd_r, dd_i8, ch_df_d, return_hat=args.gptq_sequential)
                wdd_p = wdd_h if (args.gptq_sequential and wdd_h is not None) else wdd_r
                dxs = [x + (g @ wdd_p.T) for x, g in zip(dxs, dgu)]
                del us_df, dgu, ch_df_gu, ch_df_d

                lg, lr = gptq_gains_db[g0:], gptq_rhos[g0:]
                print(
                    f"[DEC D{li:02d}/{n_dec-1}] gain=+{float(np.mean(lg)) if lg else 0.0:.2f} dB | "
                    f"rho={float(np.mean(lr)) if lr else 1.0:.3f} (max={float(np.max(lr)) if lr else 1.0:.3f}) | {time.perf_counter()-tl:.1f}s",
                    flush=True,
                )

            add_raw("dec.final_norm", load_tensor_f32(f, "transf_decoder._decoder.final_norm.weight"), "raw_fp32")
            n_raw += 1
            del dxs, enc_projs, ch_ca_kv_shared
            gc.collect()
            if _mx is not None:
                _mx.clear_cache()

    # 6. Embedded compact SentencePiece vocab JSON
    ob, lb = append_bytes(vocab_bytes)
    toc.append({"name": "cohere_vocab_json", "fmt": "raw_u8", "shape": [lb], "dtype": "uint8", "offset": ob, "nbytes": lb})
    n_raw += 1

    src_model_id = (
        args.hf_repo
        if (args.hf_repo and not Path(args.hf_repo).is_dir())
        else ("CohereLabs/cohere-transcribe-2.0-nano" if n_enc <= 24 else "CohereLabs/cohere-transcribe-2.0")
    )
    header_obj = {
        "format": "SPH3V30",
        "version": 3,
        "model_family": "cohere-transcribe-2.0",
        "model_variant": "nano" if n_enc <= 24 else "2b",
        "source_repo": f"{src_model_id} (bf16 apache-2.0)",
        "architecture_cap": "Cuckoo_v3_SPH3V30_CohereASR",
        "license": "Cuckoo-Non-Commercial-Research-1.0",
        "license_notice": "Non-Commercial Research License. No patent license is granted for commercial use.",
        "arch": {
            "enc_layers": n_enc,
            "enc_hidden": int(enc_cfg["hidden_size"]),
            "enc_inter": int(enc_cfg["intermediate_size"]),
            "enc_heads": int(enc_cfg["num_attention_heads"]),
            "enc_head_dim": int(enc_cfg["hidden_size"]) // int(enc_cfg["num_attention_heads"]),
            "enc_conv_kernel": int(enc_cfg["conv_kernel_size"]),
            "enc_subsampling_factor": int(enc_cfg["subsampling_factor"]),
            "enc_subsampling_channels": int(enc_cfg["subsampling_conv_channels"]),
            "enc_num_mel_bins": int(enc_cfg["num_mel_bins"]),
            "enc_ff_scale": float(enc_cfg["feed_forward_residual_scale"]),
            "enc_rope_theta": float(enc_cfg["rope_parameters"]["rope_theta"]),
            "dec_layers": n_dec,
            "dec_hidden": int(dec_cfg["hidden_size"]),
            "dec_inter": int(dec_cfg["intermediate_size"]),
            "dec_heads": int(dec_cfg["num_attention_heads"]),
            "dec_kv_heads": int(dec_cfg["num_key_value_heads"]),
            "dec_head_dim": int(dec_cfg["head_dim"]),
            "dec_rope_theta": float(dec_cfg["rope_parameters"]["rope_theta"]),
            "vocab_size": int(dec_cfg["vocab_size"]),
            "rms_norm_eps": float(enc_cfg["rms_norm_eps"]),
            "embed_fmt": args.embed_fmt,
            "max_audio_clip_s": 35.0,
            "overlap_chunk_second": 5.0,
            "max_length": 512,
        },
        "lut16": [round(float(x), 7) for x in S63_LUT.tolist()],
        "quant_policy": {
            "tier": args.tier,
            "embed_fmt": args.embed_fmt,
            "als_iters": int(args.als_iters),
            "h64_gptq": bool(args.h64_gptq),
            "gptq_stream": ("sequential" if args.gptq_sequential else "pure_bf16") if args.h64_gptq else "none",
            "gptq_damp": float(args.gptq_damp) if args.h64_gptq else 0.0,
            "gptq_damp_down": float(args.gptq_damp_down) if args.h64_gptq else 0.0,
            "gptq_diag_mix": float(args.gptq_diag_mix) if args.h64_gptq else 0.0,
            "gptq_mean_gain_db": round(float(np.mean(gptq_gains_db)), 3) if gptq_gains_db else 0.0,
            "gptq_max_gain_db": round(float(np.max(gptq_gains_db)), 3) if gptq_gains_db else 0.0,
            "gptq_mean_rho_bloat": round(float(np.mean(gptq_rhos)), 4) if gptq_rhos else 1.0,
            "gptq_max_rho_bloat": round(float(np.max(gptq_rhos)), 4) if gptq_rhos else 1.0,
            "i8_pw2": bool(args.i8_pw2),
            "i8_down_proj": bool(args.i8_down_proj),
            "i8_enc_layers": sorted(i8_enc),
            "i8_dec_layers": sorted(i8_dec),
            "u4_count": n_u4,
            "i8_count": n_i8,
            "raw_count": n_raw,
        },
        "toc": toc,
    }

    hdr_raw = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    hdr_padded = hdr_raw + (b" " * ((-(16 + len(hdr_raw))) & 63))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with out_p.open("wb") as fout:
        pre = SPH3_MAGIC + struct.pack("<II", 3, len(hdr_padded)) + hdr_padded
        fout.write(pre)
        h.update(pre)
        for ch in chunks:
            fout.write(ch)
            h.update(ch)

    sz = out_p.stat().st_size
    print(
        f"[DONE] {out_p} ({sz / 1e9:.3f} GB / {sz / (1024**2):.2f} MiB) | "
        f"u4={n_u4} i8={n_i8} raw={n_raw} | sha256={h.hexdigest()} | {time.perf_counter() - t0:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
