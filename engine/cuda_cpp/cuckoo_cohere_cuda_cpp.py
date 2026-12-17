#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-PyTorch ctypes wrapper for native CUDA C++17 `libcuckoo_cohere_cuda.so`."""
from __future__ import annotations

import ctypes
import json
import math
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SAMPLE_RATE = 16000


def _resample_1d_np(pcm: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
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
        spec = np.fft.rfft(pcm.astype(np.float64))
        spec_out = np.zeros(n_out // 2 + 1, dtype=np.complex128)
        k_copy = min(spec.shape[0], spec_out.shape[0])
        spec_out[:k_copy] = spec[:k_copy]
        return (np.fft.irfft(spec_out, n=n_out) * (float(n_out) / float(pcm.shape[0]))).astype(np.float32)


def _read_riff_wav_any_np(path: Path) -> tuple[np.ndarray, int] | None:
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
    if fmt_tag == 1:
        if bits == 16:
            nb = (len(pcm_bytes) // 2) * 2
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<i2").astype(np.float32) / 32768.0
        elif bits == 24:
            n_samp = len(pcm_bytes) // 3
            b = np.frombuffer(pcm_bytes[: n_samp * 3], dtype=np.uint8).reshape(n_samp, 3)
            i32 = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
            i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
            arr = i32.astype(np.float32) / 8388608.0
        elif bits == 32:
            nb = (len(pcm_bytes) // 4) * 4
            arr = np.frombuffer(pcm_bytes[:nb], dtype="<i4").astype(np.float32) / 2147483648.0
        elif bits == 8:
            arr = (np.frombuffer(pcm_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return None
    elif fmt_tag == 3:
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
        nf = arr.shape[0] // channels
        arr = arr[: nf * channels].reshape(nf, channels).mean(axis=1)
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
            out = _resample_1d_np(pcm, sr, SAMPLE_RATE)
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
    return np.ascontiguousarray(np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32) / 32768.0)


def _bind_lib(lib_path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.cuckoo_cohere_cuda_self_test.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
    lib.cuckoo_cohere_cuda_self_test.restype = ctypes.c_int
    lib.cuckoo_cohere_cuda_create.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.cuckoo_cohere_cuda_create.restype = ctypes.c_int
    lib.cuckoo_cohere_cuda_destroy.argtypes = [ctypes.c_void_p]
    lib.cuckoo_cohere_cuda_destroy.restype = None
    lib.cuckoo_cohere_cuda_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.cuckoo_cohere_cuda_get_stats.restype = None
    lib.cuckoo_cohere_cuda_transcribe_pcm_json.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.cuckoo_cohere_cuda_transcribe_pcm_json.restype = ctypes.c_int
    if hasattr(lib, "cuckoo_cohere_cuda_transcribe_pcm_batch_json"):
        lib.cuckoo_cohere_cuda_transcribe_pcm_batch_json.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.cuckoo_cohere_cuda_transcribe_pcm_batch_json.restype = ctypes.c_int
    lib.cuckoo_cohere_cuda_free_str.argtypes = [ctypes.c_void_p]
    lib.cuckoo_cohere_cuda_free_str.restype = None
    return lib


class CuckooCohereCudaCPP:
    def __init__(self, sph_path: str | Path, lib_path: str | Path | None = None, device: str | int = 0) -> None:
        if lib_path is None:
            repo_root = Path(__file__).resolve().parents[2]
            cands = [
                repo_root / "build" / "libcuckoo_cohere_cuda.so",
                Path(__file__).resolve().parent / "libcuckoo_cohere_cuda.so",
            ]
            lib_path = next((p for p in cands if p.is_file()), cands[0])
        self._lib = _bind_lib(lib_path)
        self._handle = ctypes.c_void_p(0)
        if isinstance(device, str):
            ds = device.strip().lower()
            if ds in ("", "cuda", "auto"):
                dev_id = 0
            elif ":" in ds:
                dev_id = int(ds.split(":")[-1])
            else:
                dev_id = int(ds)
        else:
            dev_id = 0 if device is None else int(device)
        if dev_id < 0:
            raise ValueError(f"Invalid CUDA device id: {device!r}")
        err = ctypes.create_string_buffer(2048)
        rc = self._lib.cuckoo_cohere_cuda_create(
            str(Path(sph_path).resolve()).encode("utf-8"),
            dev_id,
            ctypes.byref(self._handle),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        ls, wg, pg = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self._lib.cuckoo_cohere_cuda_get_stats(self._handle, ctypes.byref(ls), ctypes.byref(wg), ctypes.byref(pg))
        self.load_s = float(ls.value)
        self.weights_vram_gib = float(wg.value)
        self.peak_vram_alloc_gib = float(pg.value)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.cuckoo_cohere_cuda_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __enter__(self) -> "CuckooCohereCudaCPP":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def self_test_static(lib_path: str | Path, device_id: int = 0) -> str:
        lib = _bind_lib(lib_path)
        buf = ctypes.create_string_buffer(2048)
        rc = lib.cuckoo_cohere_cuda_self_test(int(device_id), buf, len(buf))
        msg = buf.value.decode("utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(msg)
        return msg

    def self_test(self, device_id: int = 0) -> str:
        buf = ctypes.create_string_buffer(2048)
        rc = self._lib.cuckoo_cohere_cuda_self_test(device_id, buf, len(buf))
        msg = buf.value.decode("utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(msg)
        return msg

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "en",
        mode: str = "verbatim",
        pnc: bool = True,
        max_new_tokens: int = 512,
    ) -> dict[str, Any]:
        if not getattr(self, "_handle", None) or not self._handle.value:
            raise RuntimeError("CuckooCohereCudaCPP handle is closed")
        if int(max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        pcm = load_audio_mono_16k_np(audio)
        out_ptr = ctypes.c_void_p(0)
        err = ctypes.create_string_buffer(2048)
        lang_s = "auto" if not language else str(language).strip().lower()
        rc = self._lib.cuckoo_cohere_cuda_transcribe_pcm_json(
            self._handle,
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(pcm.shape[0]),
            lang_s.encode("utf-8"),
            str(mode).encode("utf-8"),
            1 if pnc else 0,
            int(max_new_tokens),
            ctypes.byref(out_ptr),
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        try:
            ls, wg, pg = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            self._lib.cuckoo_cohere_cuda_get_stats(self._handle, ctypes.byref(ls), ctypes.byref(wg), ctypes.byref(pg))
            self.peak_vram_alloc_gib = float(pg.value)
            raw = ctypes.cast(out_ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
            return json.loads(raw)
        finally:
            self._lib.cuckoo_cohere_cuda_free_str(out_ptr)

    def transcribe_batch(
        self,
        audios: Sequence[str | Path | np.ndarray],
        language: str | None = "auto",
        mode: str = "verbatim",
        pnc: bool = True,
        max_new_tokens: int = 512,
        enc_batch_size: int = 0,
        dec_batch_size: int = 0,
        strict_gemv: bool = False,
        anti_loop: bool = True,
    ) -> list[dict[str, Any]]:
        """True GPU-batched transcription for Cohere Transcribe 2.0 (2.15B & Nano)."""
        if not getattr(self, "_handle", None) or not self._handle.value:
            raise RuntimeError("CuckooCohereCudaCPP handle is closed")
        if int(max_new_tokens) < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if int(enc_batch_size) < 0 or int(dec_batch_size) < 0:
            raise ValueError("enc_batch_size and dec_batch_size must be >= 0")

        n = len(audios)
        if n == 0:
            return []
        if not hasattr(self._lib, "cuckoo_cohere_cuda_transcribe_pcm_batch_json"):
            return [
                self.transcribe(a, language=language, mode=mode, pnc=pnc, max_new_tokens=max_new_tokens)
                for a in audios
            ]

        waves: list[np.ndarray] = []
        offsets_list: list[int] = [0]
        total_len = 0
        for item in audios:
            arr = load_audio_mono_16k_np(item)
            waves.append(arr)
            total_len += int(arr.size)
            offsets_list.append(total_len)

        pcm_concat = np.empty(total_len, dtype=np.float32)
        for i, arr in enumerate(waves):
            if arr.size > 0:
                pcm_concat[offsets_list[i] : offsets_list[i + 1]] = arr

        offsets_arr = (ctypes.c_size_t * (n + 1))(*offsets_list)
        pcm_ptr = pcm_concat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if total_len > 0 else None
        out_ptr = ctypes.c_void_p(0)
        err = ctypes.create_string_buffer(2048)
        lang_s = "auto" if not language else str(language).strip().lower()

        rc = self._lib.cuckoo_cohere_cuda_transcribe_pcm_batch_json(
            self._handle,
            pcm_ptr,
            offsets_arr,
            ctypes.c_size_t(n),
            lang_s.encode("utf-8"),
            str(mode).encode("utf-8"),
            1 if pnc else 0,
            int(max_new_tokens),
            int(enc_batch_size),
            int(dec_batch_size),
            1 if strict_gemv else 0,
            1 if anti_loop else 0,
            ctypes.byref(out_ptr),
            err,
            len(err),
        )
        if rc != 0 or not out_ptr:
            raise RuntimeError(err.value.decode("utf-8", errors="replace"))
        try:
            ls, wg, pg = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            self._lib.cuckoo_cohere_cuda_get_stats(self._handle, ctypes.byref(ls), ctypes.byref(wg), ctypes.byref(pg))
            self.peak_vram_alloc_gib = float(pg.value)
            raw = ctypes.cast(out_ptr, ctypes.c_char_p).value.decode("utf-8", errors="replace")
            return json.loads(raw)
        finally:
            self._lib.cuckoo_cohere_cuda_free_str(out_ptr)
