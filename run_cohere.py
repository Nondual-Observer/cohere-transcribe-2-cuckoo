#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Cohere Transcribe 2.0 Cuckoo Runner & Python API powered by the prebuilt
`cuckoo-engine` Binary SDK (`libsph_shared` C11 ABI + `cuckoo_asr` CLI fallback).
Supports both Cohere Transcribe 2.0 (2.15B, 1.15 GB) and Cohere Transcribe 2.0 Nano (456M, 288 MB).

CLI quickstart:
  python3 run_cohere.py audio.mp3
  python3 run_cohere.py --backend cuda --audio audio.wav --lang en --mode verbatim --out out.txt
  python3 run_cohere.py --audio meeting.wav --vad energy --srt meeting.srt
  python3 run_cohere.py --self-test

Python API quickstart:
  from run_cohere import load_cohere
  with load_cohere("cohere_transcribe_2_cuckoo.sph") as model:
      res = model.transcribe("audio.wav", language="auto", mode="clean")
      print(res["text"])
"""
from __future__ import annotations

import argparse
import array
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.vad import (  # noqa: E402
    COHERE_MAX_SEGMENT_S,
    decode_audio_16k,
    format_srt,
    format_vtt,
    pack_vad_chunks,
    transcribe_with_vad,
)
from python import cuckoo_engine as sdk  # noqa: E402

SAMPLE_RATE = 16000
SPH3_MAGIC = b"SPH3V30\x00"
DEFAULT_SPH_NAMES = (
    "cohere_transcribe_2_cuckoo.sph",
    "cohere_transcribe_2_nano_cuckoo.sph",
)
DEFAULT_SPH_NAME = DEFAULT_SPH_NAMES[0]
SUPPORTED_LANGS = ("auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")


def _has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        return subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        ).returncode == 0
    except Exception:
        return False


def detect_best_backend() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "metal"
    if _has_nvidia_gpu():
        return "cuda"
    return "cpu"


def _normalize_backend_name(backend: str) -> str:
    b = (backend or "auto").strip().lower()
    if b == "mlx":
        return "metal"
    if b not in ("auto", "metal", "cuda", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r} (expected 'auto', 'metal', 'cuda', or 'cpu')")
    return b


def resolve_sph_path(sph_arg: str | None) -> Path:
    if sph_arg:
        p = Path(sph_arg)
        if not p.exists():
            raise FileNotFoundError(f"Specified --sph file not found: {p}")
        return p
    env_p = os.environ.get("CUCKOO_COHERE_SPH")
    candidates: list[Path] = []
    if env_p:
        candidates.append(Path(env_p))
    for nm in DEFAULT_SPH_NAMES:
        candidates.extend([
            Path.cwd() / nm,
            ROOT / nm,
            ROOT / "weights" / nm,
        ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find {DEFAULT_SPH_NAME} (or Nano .sph). "
        f"Pass --sph /path/to/{DEFAULT_SPH_NAME} or set CUCKOO_COHERE_SPH."
    )


def load_audio_16k(audio: str | Path | np.ndarray) -> np.ndarray:
    """Decode any audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4) or ndarray to 16 kHz mono float32."""
    return decode_audio_16k(audio)


def _write_wav_f32(path: Path, pcm: np.ndarray) -> None:
    """Write lossless 16 kHz mono IEEE float32 RIFF/WAVE (fmt=3, bits=32)."""
    clean = np.ascontiguousarray(np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")
    payload = clean.tobytes()
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 32)
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE") + fmt_chunk + data_chunk
    path.write_bytes(riff)


def _pcm_to_f32_array(pcm: np.ndarray) -> array.array:
    clean = np.ascontiguousarray(np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")
    arr = array.array("f")
    arr.frombytes(clean.tobytes())
    return arr


def _candidate_bundle_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("CUCKOO_ENGINE_DIR")
    if env_dir:
        base = Path(env_dir)
        dirs.extend([base / "lib", base / "bin", base])
    for base in (ROOT, Path.cwd()):
        dirs.extend([base / "lib", base / "bin"])
        if base.is_dir():
            for sub in sorted(base.glob("cuckoo-engine-bin-*")):
                if sub.is_dir():
                    dirs.extend([sub / "lib", sub / "bin", sub])
    dirs.extend([ROOT / "python" / "lib", ROOT / "python"])
    return dirs


def find_sdk_library(lib_path: str | Path | None = None) -> str | None:
    """Locate prebuilt `libsph_shared.{dylib,so,dll}` in `./lib`, `CUCKOO_ENGINE_DIR`, or `CUCKOO_LIB_PATH`."""
    if lib_path:
        p = Path(lib_path)
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"Cuckoo shared library not found at: {p}")
    env_p = os.environ.get("CUCKOO_LIB_PATH")
    if env_p and Path(env_p).is_file():
        return str(Path(env_p).resolve())
    names = ["libsph_shared.dylib"] if sys.platform == "darwin" else (
        ["sph_shared.dll", "libsph_shared.dll"] if sys.platform == "win32" else ["libsph_shared.so"]
    )
    for d in _candidate_bundle_dirs():
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand.resolve())
    return None


def find_asr_cli(cli_path: str | Path | None = None) -> str | None:
    """Locate prebuilt `cuckoo_asr` CLI binary in `./bin`, `CUCKOO_ENGINE_DIR`, `CUCKOO_ASR_BIN`, or `PATH`."""
    if cli_path:
        p = Path(cli_path)
        if p.is_file():
            return str(p.resolve())
        raise FileNotFoundError(f"cuckoo_asr binary not found at: {p}")
    env_bin = os.environ.get("CUCKOO_ASR_BIN")
    if env_bin and Path(env_bin).is_file():
        return str(Path(env_bin).resolve())
    names = ["cuckoo_asr.exe", "cuckoo_asr"] if sys.platform == "win32" else ["cuckoo_asr"]
    for d in _candidate_bundle_dirs():
        for name in names:
            cand = d / name
            if cand.is_file():
                return str(cand.resolve())
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def extract_cohere_vocab_meta(sph_path: str | Path) -> dict[str, Any]:
    """Read embedded `cohere_vocab_json` special token and language IDs from an SPH3V30 container."""
    p = Path(sph_path)
    if not p.is_file():
        raise FileNotFoundError(f"SPH3 file not found: {p}")
    fsize = p.stat().st_size
    if fsize < 16:
        raise ValueError(f"Truncated SPH3 file ({fsize} bytes): {p}")
    with p.open("rb") as f:
        prefix = f.read(16)
        if prefix[:8] != SPH3_MAGIC:
            raise ValueError(f"Invalid SPH3 magic in {p}")
        ver, hlen = struct.unpack("<II", prefix[8:16])
        if ver != 3 or hlen == 0 or 16 + hlen > fsize:
            raise ValueError(f"Corrupt SPH3 header (version={ver}, header_len={hlen}, file_size={fsize})")
        try:
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed SPH3 JSON header in {p}: {exc}") from exc
        if not isinstance(hdr, dict):
            raise ValueError(f"SPH3 header must be a JSON object: {p}")
        toc = hdr.get("toc")
        if not isinstance(toc, list):
            raise ValueError(f"Missing TOC in SPH3 header: {p}")
        base_off = 16 + hlen
        for entry in toc:
            if isinstance(entry, dict) and entry.get("name") == "cohere_vocab_json":
                rel_off = int(entry.get("offset", -1))
                nbytes = int(entry.get("nbytes", 0))
                abs_off = base_off + rel_off
                if rel_off < 0 or nbytes <= 0 or abs_off + nbytes > fsize:
                    raise ValueError(f"Out-of-bounds cohere_vocab_json asset in {p}")
                f.seek(abs_off)
                try:
                    payload = json.loads(f.read(nbytes).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Malformed cohere_vocab_json payload in {p}: {exc}") from exc
                if not isinstance(payload, dict) or not isinstance(payload.get("tokens"), dict):
                    raise ValueError(f"Malformed cohere_vocab_json payload in {p}")
                return payload
    raise ValueError(f"Embedded cohere_vocab_json asset not found in {p}")


def build_cohere_prompt_ids(
    vocab_meta: dict[str, Any],
    language: str | None = "auto",
    mode: str = "verbatim",
    pnc: bool = True,
) -> list[int]:
    """Construct exact 6-token Cohere Transcribe 2.0 decoder prompt IDs."""
    if mode not in ("clean", "verbatim"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'clean' or 'verbatim'")
    lang_s = "auto" if not language else str(language).strip().lower()
    if lang_s not in SUPPORTED_LANGS:
        raise ValueError(f"Unsupported language {language!r}; supported: {SUPPORTED_LANGS}")
    t_map = vocab_meta.get("tokens")
    langs = vocab_meta.get("languages")
    if not isinstance(t_map, dict) or not isinstance(langs, dict):
        raise ValueError("Invalid cohere_vocab_json metadata: missing 'tokens' or 'languages'")
    pnc_key = "pnc" if pnc else "nopnc"
    for req_k in ("decoder_start", "startofcontext", "startoftranscript", pnc_key, mode, "unklang"):
        if req_k not in t_map:
            raise ValueError(f"Missing required token '{req_k}' in cohere_vocab_json")
    lang_id = int(t_map["unklang"]) if lang_s == "auto" else int(langs[lang_s])
    return [
        int(t_map["decoder_start"]),
        int(t_map["startofcontext"]),
        int(t_map["startoftranscript"]),
        int(t_map[pnc_key]),
        int(t_map[mode]),
        lang_id,
    ]


def _sdk_install_hint() -> str:
    return (
        "Prebuilt Cuckoo Binary SDK (`libsph_shared` or `cuckoo_asr`) not found. "
        "Download the platform bundle (cuckoo-engine-bin-macos-arm64-metal.tar.gz, "
        "cuckoo-engine-bin-linux-x86_64-cuda.tar.gz, or cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) "
        "from GitHub Releases, unpack `bin/` and `lib/` into this repository root, "
        "or set CUCKOO_ENGINE_DIR=/path/to/unpacked-sdk."
    )


class CuckooCohere:
    """Unified Cohere Transcribe 2.0 Cuckoo runner over the frozen `cuckoo-engine` Binary SDK."""

    def __init__(
        self,
        sph_path: str | Path,
        backend: str = "auto",
        threads: int = 0,
        lib_path: str | Path | None = None,
        asr_bin: str | Path | None = None,
        dither: float = 1e-5,
        unload_encoder: bool = False,
        cpu_fast_q8: bool = True,
        compute: str = "turbo",
    ) -> None:
        if compute not in ("turbo", "strict_fp32"):
            raise ValueError(f"Unsupported compute mode {compute!r} (expected 'turbo' or 'strict_fp32')")
        self.sph_path = Path(sph_path).resolve()
        if not self.sph_path.is_file():
            raise FileNotFoundError(f"SPH3 file not found: {self.sph_path}")
        self.backend = _normalize_backend_name(backend)
        self.threads = max(0, min(256, int(threads)))
        self.dither = float(dither)
        self.unload_encoder = bool(unload_encoder)
        self.compute = compute
        self.cpu_fast_q8 = False if compute == "strict_fp32" else bool(cpu_fast_q8)
        self._vocab_meta = extract_cohere_vocab_meta(self.sph_path)
        self._model: sdk.CuckooModel | None = None
        self._session: sdk.CuckooSession | None = None
        self._session_dither: float = self.dither
        self._asr_bin: Path | None = None
        self.active_backend: str = self.backend

        sdk_err: Exception | None = None
        if asr_bin is None:
            resolved_lib = find_sdk_library(lib_path)
            if resolved_lib is not None or lib_path is not None:
                try:
                    self._model = sdk.CuckooModel(self.sph_path, lib_path=resolved_lib)
                    self._session = self._model.create_session(
                        backend=self.backend,
                        threads=self.threads,
                        audio_dither=self.dither,
                        compute=self.compute,
                        cpu_fast_q8=self.cpu_fast_q8,
                    )
                    self._session_dither = self.dither
                    pol_name = self._session.policy.backend_name.decode("utf-8", errors="replace").strip()
                    self.active_backend = pol_name or self.backend
                    return
                except (FileNotFoundError, OSError) as exc:
                    sdk_err = exc
                    self.close()
                    if lib_path is not None:
                        raise FileNotFoundError(f"Could not load requested libsph_shared at {lib_path}: {exc}") from exc

        found_cli = find_asr_cli(asr_bin)
        if found_cli is not None:
            self._asr_bin = Path(found_cli).resolve()
            self.active_backend = self.backend
            return

        detail = f" ({sdk_err})" if sdk_err is not None else ""
        raise FileNotFoundError(f"{_sdk_install_hint()}{detail}")

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        if self._model is not None:
            self._model.close()
            self._model = None

    def __enter__(self) -> "CuckooCohere":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _run_chunk_cli(
        self,
        chunk: np.ndarray,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        dither: float,
        unload_encoder: bool,
        cpu_fast_q8: bool,
    ) -> dict[str, Any]:
        if self._asr_bin is None:
            raise RuntimeError("cuckoo_asr binary handle is not initialized")
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "chunk_16k_f32.wav"
            _write_wav_f32(wav_p, chunk)
            cmd = [
                str(self._asr_bin),
                "--model", str(self.sph_path),
                "--audio", str(wav_p),
                "--backend", self.backend,
                "--max-tokens", str(int(max_new_tokens)),
                "--prompt", ",".join(str(x) for x in prompt_ids),
                "--dither", f"{float(dither):.8g}",
                "--json",
            ]
            if self.threads > 0:
                cmd += ["--threads", str(self.threads)]
            if self.compute == "strict_fp32":
                cmd.append("--strict-fp32")
            else:
                cmd.append("--cpu-fast-q8" if cpu_fast_q8 else "--cpu-strict-f32")
            if unload_encoder:
                cmd.append("--unload-encoder")
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    proc.stderr.strip() or proc.stdout.strip() or f"cuckoo_asr failed (rc={proc.returncode})"
                )
            data = json.loads(proc.stdout)
            return {
                "text": str(data.get("text", "")).strip(),
                "num_tokens": int(data.get("num_tokens", 0)),
                "enc_s": float(data.get("encode_ms", 0.0)) * 1e-3,
                "dec_s": float(data.get("decode_ms", 0.0)) * 1e-3,
                "backend": self.backend,
            }

    def _run_chunk(
        self,
        chunk: np.ndarray,
        prompt_ids: list[int],
        *,
        max_new_tokens: int,
        dither: float,
        unload_encoder: bool,
        cpu_fast_q8: bool,
    ) -> dict[str, Any]:
        if self._model is not None and self._session is not None:
            if abs(float(dither) - self._session_dither) > 1e-12:
                self._session.close()
                self._session = self._model.create_session(
                    backend=self.backend,
                    threads=self.threads,
                    audio_dither=float(dither),
                    compute=self.compute,
                    cpu_fast_q8=self.cpu_fast_q8,
                )
                self._session_dither = float(dither)
            eff_q8 = False if self.compute == "strict_fp32" else bool(cpu_fast_q8)
            res = self._session.transcribe_pcm(
                _pcm_to_f32_array(chunk),
                prompt_ids=prompt_ids,
                unload_encoder=unload_encoder,
                max_tokens=int(max_new_tokens),
                compute=self.compute,
                cpu_fast_q8=eff_q8,
            )
            return {
                "text": res.text.strip(),
                "num_tokens": int(res.num_tokens),
                "enc_s": float(res.encode_ms) * 1e-3,
                "dec_s": float(res.decode_ms) * 1e-3,
                "backend": res.backend_name or self.active_backend,
            }
        return self._run_chunk_cli(
            chunk,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            dither=dither,
            unload_encoder=unload_encoder,
            cpu_fast_q8=cpu_fast_q8,
        )

    def transcribe(
        self,
        audio: str | Path | np.ndarray,
        language: str | None = "en",
        mode: str = "verbatim",
        pnc: bool = True,
        max_new_tokens: int = 512,
        dither: float | None = None,
        unload_encoder: bool | None = None,
        cpu_fast_q8: bool | None = None,
    ) -> dict[str, Any]:
        if int(max_new_tokens) < 1 or int(max_new_tokens) > 4096:
            raise ValueError(f"max_new_tokens must be in 1..4096, got {max_new_tokens}")
        lang_s = "auto" if not language else str(language).strip().lower()
        prompt_ids = build_cohere_prompt_ids(self._vocab_meta, language=lang_s, mode=mode, pnc=bool(pnc))

        pcm = decode_audio_16k(audio)
        dur_s = round(len(pcm) / float(SAMPLE_RATE), 4)
        if pcm.size == 0:
            return {
                "text": "",
                "language": lang_s,
                "mode": mode,
                "audio_s": 0.0,
                "duration_s": 0.0,
                "enc_s": 0.0,
                "dec_s": 0.0,
                "total_s": 0.0,
                "rtfx": 0.0,
                "tokens": 0,
                "chunks": 0,
                "segments": [],
                "backend": self.active_backend,
            }

        eff_dither = self.dither if dither is None else float(dither)
        use_unload = self.unload_encoder if unload_encoder is None else bool(unload_encoder)
        use_fast_q8 = self.cpu_fast_q8 if cpu_fast_q8 is None else bool(cpu_fast_q8)
        spans = pack_vad_chunks([(0, int(pcm.size))], max_chunk_s=COHERE_MAX_SEGMENT_S)

        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        tot_enc_s = 0.0
        tot_dec_s = 0.0
        tot_tokens = 0
        active_bk = self.active_backend

        for s_idx, e_idx in spans:
            chunk = np.ascontiguousarray(pcm[s_idx:e_idx], dtype=np.float32)
            out = self._run_chunk(
                chunk,
                prompt_ids,
                max_new_tokens=int(max_new_tokens),
                dither=eff_dither,
                unload_encoder=use_unload,
                cpu_fast_q8=use_fast_q8,
            )
            tot_enc_s += float(out["enc_s"])
            tot_dec_s += float(out["dec_s"])
            tot_tokens += int(out["num_tokens"])
            active_bk = str(out.get("backend") or active_bk)
            txt = str(out["text"]).strip()
            if txt:
                texts.append(txt)
                segments.append({
                    "start": round(s_idx / float(SAMPLE_RATE), 3),
                    "end": round(e_idx / float(SAMPLE_RATE), 3),
                    "text": txt,
                })

        tot_s = tot_enc_s + tot_dec_s
        sep = "" if lang_s in ("ja", "zh") else " "
        return {
            "text": sep.join(texts).strip(),
            "language": lang_s,
            "mode": mode,
            "audio_s": dur_s,
            "duration_s": dur_s,
            "enc_s": round(tot_enc_s, 5),
            "dec_s": round(tot_dec_s, 5),
            "total_s": round(tot_s, 5),
            "rtfx": round(dur_s / max(tot_s, 1e-9), 2) if tot_s > 0.0 else 0.0,
            "tokens": tot_tokens,
            "chunks": len(spans),
            "segments": segments,
            "backend": active_bk,
        }

    def transcribe_batch(
        self,
        audios: list[str | Path | np.ndarray],
        language: str | None = "auto",
        mode: str = "verbatim",
        pnc: bool = True,
        max_new_tokens: int = 512,
        **_kwargs: Any,
    ) -> list[dict[str, Any]]:
        return [
            self.transcribe(a, language=language, mode=mode, pnc=pnc, max_new_tokens=max_new_tokens)
            for a in audios
        ]


def load_cohere(
    sph_path: str | Path | None = None,
    backend: str = "auto",
    threads: int = 0,
    lib_path: str | Path | None = None,
    asr_bin: str | Path | None = None,
    dither: float = 1e-5,
    unload_encoder: bool = False,
    cpu_fast_q8: bool = True,
    compute: str = "turbo",
) -> CuckooCohere:
    """Load Cohere Transcribe 2.0 Cuckoo (2.15B or Nano) via the unified `cuckoo-engine` Binary SDK."""
    sph = resolve_sph_path(str(sph_path) if sph_path is not None else None)
    bk = _normalize_backend_name(backend)
    return CuckooCohere(
        sph,
        backend=bk,
        threads=threads,
        lib_path=lib_path,
        asr_bin=asr_bin,
        dither=dither,
        unload_encoder=unload_encoder,
        cpu_fast_q8=cpu_fast_q8,
        compute=compute,
    )


def run_sdk_self_test(
    lib_path: str | Path | None = None,
    asr_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Verify frozen C11 ABI header parity, ctypes struct sizes, prompt builder, and optional SDK binary."""
    hdr = ROOT / "include" / "sph" / "sph_format.h"
    status_vals = sdk.verify_abi_constants_against_header(hdr)
    sdk._verify_abi_struct_sizes()

    sample_meta = {
        "tokens": {
            "decoder_start": 13764,
            "startofcontext": 7,
            "startoftranscript": 4,
            "pnc": 5,
            "nopnc": 6,
            "clean": 10,
            "verbatim": 9,
            "unklang": 8,
            "eos": 3,
            "pad": 2,
        },
        "languages": {lang: 20 + i for i, lang in enumerate(SUPPORTED_LANGS[1:])},
    }
    if build_cohere_prompt_ids(sample_meta, language="en", mode="verbatim", pnc=True) != [13764, 7, 4, 5, 9, 23]:
        raise RuntimeError("Cohere EN verbatim prompt token contract mismatch")
    if build_cohere_prompt_ids(sample_meta, language="auto", mode="clean", pnc=False) != [13764, 7, 4, 6, 10, 8]:
        raise RuntimeError("Cohere auto clean/nopnc prompt token contract mismatch")

    lib_found = find_sdk_library(lib_path)
    lib_loaded = False
    if lib_found is not None:
        sdk.load_library(lib_found)
        lib_loaded = True

    cli_found = find_asr_cli(asr_bin)
    return {
        "abi_constants_verified": len(status_vals),
        "default_backend": detect_best_backend(),
        "libsph_shared_path": lib_found,
        "libsph_shared_loaded": lib_loaded,
        "cuckoo_asr_path": cli_found,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Cohere Transcribe 2.0 Cuckoo runner powered by the prebuilt cuckoo-engine Binary SDK"
    )
    ap.add_argument("audio_pos", nargs="?", default=None, help="Input audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4)")
    ap.add_argument("--backend", choices=["auto", "metal", "cuda", "cpu"], default="auto")
    ap.add_argument("--self-test", action="store_true", help="Verify frozen C11 ABI parity, prompt contract, and SDK discovery")
    ap.add_argument("--sph", default=None, help="Path to cohere_transcribe_2_cuckoo.sph (or Nano .sph)")
    ap.add_argument("--audio", default=None, help="Input audio file path")
    ap.add_argument("--lang", default="auto", choices=list(SUPPORTED_LANGS), help="Language code or 'auto' (<|unklang|>)")
    ap.add_argument("--mode", default="verbatim", choices=["clean", "verbatim"], help="Transcript mode ('verbatim' or 'clean')")
    ap.add_argument("--no-pnc", action="store_true", help="Disable punctuation and capitalization")
    ap.add_argument("--dither", type=float, default=1e-5, help="Deterministic audio dither (default: 1e-5)")
    ap.add_argument("--strict-fp32", action="store_true", help="Force 0-ULP FP32 conformance mode (disables Turbo FP16, swizzle, CPU FAST_Q8)")
    ap.add_argument("--cpu-fast-q8", action="store_true", help="Enable anchor-safe CPU FAST_Q8 quantization (default: on in turbo mode)")
    ap.add_argument("--cpu-strict-f32", action="store_true", help="Disable CPU FAST_Q8 quantization while keeping GPU turbo kernels")
    ap.add_argument("--unload-encoder", action="store_true", help="Unload encoder weights immediately after encode")
    ap.add_argument("--vad", default="off", choices=["off", "auto", "energy", "silero"], help="Optional VAD pre-segmentation (default: off)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max decoded tokens per chunk")
    ap.add_argument("--threads", "-t", type=int, default=0, help="CPU worker threads (0 = auto)")
    ap.add_argument("--lib-path", default=None, help="Optional explicit path to libsph_shared.{dylib,so,dll}")
    ap.add_argument("--asr-bin", default=None, help="Optional explicit path to cuckoo_asr binary")
    ap.add_argument("--out", default=None, help="Write plain-text transcript to file")
    ap.add_argument("--json", default=None, help="Write JSON result with timings to file")
    ap.add_argument("--srt", default=None, help="Write SubRip (.srt) subtitles to file")
    ap.add_argument("--vtt", default=None, help="Write WebVTT (.vtt) subtitles to file")
    args = ap.parse_args()

    if args.max_tokens < 1 or args.max_tokens > 4096:
        ap.error("--max-tokens must be in 1..4096")

    if args.self_test:
        info = run_sdk_self_test(lib_path=args.lib_path, asr_bin=args.asr_bin)
        print(
            f"[PASS] Cohere Transcribe 2.0 Cuckoo Binary SDK self-test "
            f"(abi_constants={info['abi_constants_verified']}, backend={info['default_backend']}, "
            f"libsph_loaded={info['libsph_shared_loaded']}, cli={info['cuckoo_asr_path'] or 'not_installed'})",
            flush=True,
        )
        raise SystemExit(0)

    audio_in = args.audio or args.audio_pos
    if not audio_in:
        ap.error("Provide an audio file (e.g. `python3 run_cohere.py sample.wav`)")

    compute_mode = "strict_fp32" if args.strict_fp32 else "turbo"
    eff_cpu_q8 = False if (args.strict_fp32 or args.cpu_strict_f32) else True
    sph = resolve_sph_path(args.sph)
    with load_cohere(
        sph,
        backend=args.backend,
        threads=args.threads,
        lib_path=args.lib_path,
        asr_bin=args.asr_bin,
        dither=args.dither,
        unload_encoder=args.unload_encoder,
        cpu_fast_q8=eff_cpu_q8,
        compute=compute_mode,
    ) as model:
        vad_mode = "energy" if ((args.srt or args.vtt) and args.vad == "off") else args.vad
        res = transcribe_with_vad(
            model,
            audio_in,
            vad_mode=vad_mode,
            language=args.lang,
            mode=args.mode,
            pnc=(not args.no_pnc),
            max_new_tokens=args.max_tokens,
        )

    print(
        f"[{str(res.get('backend', args.backend)).upper()}] {float(res.get('audio_s', 0.0)):.2f}s audio | "
        f"{float(res.get('total_s', 0.0)):.3f}s infer | {float(res.get('rtfx', 0.0)):.2f}x RT | "
        f"tokens={res.get('tokens', 0)}",
        file=sys.stderr,
    )
    print(res["text"])
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(str(res["text"]).strip() + "\n", encoding="utf-8")
    if args.json:
        js_p = Path(args.json)
        js_p.parent.mkdir(parents=True, exist_ok=True)
        js_p.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.srt:
        srt_p = Path(args.srt)
        srt_p.parent.mkdir(parents=True, exist_ok=True)
        srt_p.write_text(format_srt(res.get("segments") or []), encoding="utf-8")
    if args.vtt:
        vtt_p = Path(args.vtt)
        vtt_p.parent.mkdir(parents=True, exist_ok=True)
        vtt_p.write_text(format_vtt(res.get("segments") or []), encoding="utf-8")


if __name__ == "__main__":
    main()
