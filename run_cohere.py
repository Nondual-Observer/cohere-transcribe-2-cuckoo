#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Cohere Transcribe 2.0 Cuckoo Runner & Python API (`mlx` Metal, native `cuda` C++17, pure `cpu` C++17).
Supports both Cohere Transcribe 2.0 (2.15B, 1.15 GB) and Cohere Transcribe 2.0 Nano (456M, 288 MB).

CLI quickstart:
  python3 run_cohere.py audio.mp3
  python3 run_cohere.py --backend cuda --audio audio.wav --lang en --mode verbatim --out out.txt
  python3 run_cohere.py --backend mlx --audio meeting.wav --vad energy --srt meeting.srt
  python3 run_cohere.py --backend mlx --self-test

Python API quickstart:
  from run_cohere import load_cohere
  model = load_cohere("cohere_transcribe_2_cuckoo.sph")  # auto-selects Metal, CUDA, or CPU C++17
  res = model.transcribe("audio.wav", language="auto", mode="clean")
  print(res["text"])
"""
from __future__ import annotations

import argparse
import importlib.util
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

from engine.vad import decode_audio_16k, format_srt, format_vtt, transcribe_with_vad

ROOT = Path(__file__).resolve().parent
DEFAULT_SPH_NAMES = (
    "cohere_transcribe_2_cuckoo.sph",
    "cohere_transcribe_2_nano_cuckoo.sph",
)
DEFAULT_SPH_NAME = DEFAULT_SPH_NAMES[0]
SUPPORTED_LANGS = ("auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")


def _find_cuda_bin(explicit_bin: str | None = None) -> Path | None:
    cands = [Path(explicit_bin)] if explicit_bin else [
        ROOT / "build" / "cuckoo_cohere_cuda",
        ROOT / "build" / "Release" / "cuckoo_cohere_cuda.exe",
        ROOT / "build" / "cuckoo_cohere_cuda.exe",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def _find_cuda_lib() -> Path | None:
    for c in (
        ROOT / "build" / "libcuckoo_cohere_cuda.so",
        ROOT / "build" / "Release" / "cuckoo_cohere_cuda.dll",
        ROOT / "build" / "cuckoo_cohere_cuda.dll",
        ROOT / "engine" / "cuda_cpp" / "libcuckoo_cohere_cuda.so",
    ):
        if c.exists():
            return c
    return None


def _find_cpu_bin(explicit_bin: str | None = None) -> Path | None:
    cands = [Path(explicit_bin)] if explicit_bin else [
        ROOT / "build" / "cuckoo_cohere",
        ROOT / "build" / "Release" / "cuckoo_cohere.exe",
        ROOT / "build" / "cuckoo_cohere.exe",
    ]
    for c in cands:
        if c.exists():
            return c
    return None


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
        if importlib.util.find_spec("mlx") is not None:
            return "mlx"
    has_gpu = _has_nvidia_gpu()
    if has_gpu and (_find_cuda_lib() is not None or _find_cuda_bin() is not None):
        return "cuda"
    if _find_cpu_bin() is not None:
        return "cpu"
    if importlib.util.find_spec("mlx") is not None:
        return "mlx"
    return "cuda" if has_gpu else "cpu"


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
    """Write lossless 16 kHz mono IEEE float32 RIFF/WAVE (`fmt=3, bits=32`) for exact C++ CPU parity."""
    clean = np.ascontiguousarray(np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0), dtype="<f4")
    payload = clean.tobytes()
    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 3, 1, 16000, 16000 * 4, 4, 32)
    data_chunk = struct.pack("<4sI", b"data", len(payload)) + payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE") + fmt_chunk + data_chunk
    path.write_bytes(riff)


class CuckooCohereCPU:
    """Zero-dependency Python API wrapper around the standalone C++17 `cuckoo_cohere` CPU binary."""

    def __init__(self, sph_path: str | Path, cpu_bin: str | Path | None = None, threads: int = 0) -> None:
        self.sph_path = Path(sph_path).resolve()
        if not self.sph_path.exists():
            raise FileNotFoundError(f"SPH3 file not found: {self.sph_path}")
        resolved_bin = _find_cpu_bin(str(cpu_bin) if cpu_bin else None)
        if resolved_bin is None:
            raise FileNotFoundError(
                "Compiled CPU binary `cuckoo_cohere` not found. "
                "Build with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
            )
        self.cpu_bin = resolved_bin.resolve()
        self.threads = min(256, threads) if threads > 0 else max(2, min(8, os.cpu_count() or 4))

    def self_test(self) -> str:
        res = subprocess.run([str(self.cpu_bin), "--self-test"], capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip() or f"rc={res.returncode}")
        return res.stdout.strip()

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
        if mode not in ("clean", "verbatim"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'clean' or 'verbatim'")
        if int(max_new_tokens) < 1 or int(max_new_tokens) > 4096:
            raise ValueError(f"max_new_tokens must be in 1..4096, got {max_new_tokens}")
        lang_s = "auto" if not language else str(language).strip().lower()
        if lang_s not in SUPPORTED_LANGS:
            raise ValueError(f"Unsupported language {language!r}; supported: {SUPPORTED_LANGS}")
        pcm = decode_audio_16k(audio)
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "in16k_f32.wav"
            json_p = Path(td) / "out.json"
            _write_wav_f32(wav_p, pcm)
            cmd = [
                str(self.cpu_bin),
                "--sph", str(self.sph_path),
                "--wav", str(wav_p),
                "--lang", lang_s,
                "--mode", mode,
                "--max-tokens", str(int(max_new_tokens)),
                "--threads", str(int(self.threads)),
                "--dither", f"{float(dither):.8g}",
                "--json", str(json_p),
            ]
            if not pnc:
                cmd.append("--no-pnc")
            if not anti_loop:
                cmd.append("--no-anti-loop")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not json_p.exists():
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip() or f"cuckoo_cohere failed (rc={proc.returncode})")
            return json.loads(json_p.read_text(encoding="utf-8"))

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
    device: int = 0,
    threads: int = 0,
    cpu_bin: str | None = None,
) -> Any:
    """Load `CuckooCohereMLX` (Apple Metal), `CuckooCohereCudaCPP` (CUDA C++17), or `CuckooCohereCPU` (CPU C++17)."""
    sph = resolve_sph_path(str(sph_path) if sph_path is not None else None)
    bk = detect_best_backend() if backend == "auto" else backend
    if bk == "mlx":
        from engine.metal_mlx.cuckoo_cohere_mlx import CuckooCohereMLX

        return CuckooCohereMLX(str(sph))
    if bk == "cuda":
        cuda_lib = _find_cuda_lib()
        if cuda_lib is None:
            raise FileNotFoundError(
                "Compiled CUDA library libcuckoo_cohere_cuda.so not found. "
                "Build with: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"
            )
        from engine.cuda_cpp.cuckoo_cohere_cuda_cpp import CuckooCohereCudaCPP

        return CuckooCohereCudaCPP(str(sph), str(cuda_lib), device=device)
    if bk == "cpu":
        return CuckooCohereCPU(sph, cpu_bin=cpu_bin, threads=threads)
    raise ValueError(f"Unsupported backend: {bk!r} (use 'auto', 'mlx', 'cuda', or 'cpu')")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cohere Transcribe 2.0 Cuckoo runner (Apple MLX Metal, native CUDA C++17, pure CPU C++17)")
    ap.add_argument("audio_pos", nargs="?", default=None, help="Input audio file (.wav, .mp3, .m4a, .flac, .ogg, .mp4)")
    ap.add_argument("--backend", choices=["auto", "mlx", "cuda", "cpu"], default="auto")
    ap.add_argument("--self-test", action="store_true", help="Run weight-free kernel parity self-test")
    ap.add_argument("--sph", default=None, help="Path to cohere_transcribe_2_cuckoo.sph (or Nano .sph)")
    ap.add_argument("--audio", default=None, help="Input audio file path")
    ap.add_argument("--lang", default="auto", choices=list(SUPPORTED_LANGS), help="Language code or 'auto' (<|unklang|>)")
    ap.add_argument("--mode", default="verbatim", choices=["clean", "verbatim"], help="Transcript mode ('verbatim' or 'clean')")
    ap.add_argument("--no-pnc", action="store_true", help="Disable punctuation and capitalization")
    ap.add_argument("--vad", default="off", choices=["off", "auto", "energy", "silero"], help="Optional VAD pre-segmentation (default: off)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max decoded tokens per chunk")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    ap.add_argument("--threads", "-t", type=int, default=0, help="CPU thread count (0=auto)")
    ap.add_argument("--out", default=None, help="Write plain-text transcript to file")
    ap.add_argument("--json", default=None, help="Write JSON result with timings to file")
    ap.add_argument("--srt", default=None, help="Write SubRip (.srt) subtitles to file")
    ap.add_argument("--vtt", default=None, help="Write WebVTT (.vtt) subtitles to file")
    ap.add_argument("--cpu-bin", default=None, help="Optional compiled C++ CPU binary")
    ap.add_argument("--cuda-bin", default=None, help="Optional compiled C++ CUDA binary")
    args = ap.parse_args()

    if args.max_tokens < 1:
        ap.error("--max-tokens must be >= 1")
    backend = detect_best_backend() if args.backend == "auto" else args.backend
    audio_in = args.audio or args.audio_pos

    if args.self_test:
        if backend == "cpu":
            b = _find_cpu_bin(args.cpu_bin)
            if not b:
                raise SystemExit("CPU binary not built. Run: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j")
            raise SystemExit(subprocess.call([str(b), "--self-test"]))
        if backend == "cuda":
            b = _find_cuda_bin(args.cuda_bin)
            if b:
                raise SystemExit(subprocess.call([str(b), "--self-test", "--device", str(args.device)]))
            lib = _find_cuda_lib()
            if not lib:
                raise SystemExit("CUDA binary/library not built. Run: cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j")
            from engine.cuda_cpp.cuckoo_cohere_cuda_cpp import CuckooCohereCudaCPP

            print(CuckooCohereCudaCPP.self_test_static(str(lib), args.device))
            return
        raise SystemExit(
            subprocess.call(
                [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
                cwd=str(ROOT),
            )
        )

    if not audio_in:
        ap.error("Provide an audio file (e.g. `python3 run_cohere.py sample.wav`)")

    sph = resolve_sph_path(args.sph)
    model = load_cohere(sph, backend=backend, device=args.device, threads=args.threads, cpu_bin=args.cpu_bin)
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
        f"[{backend.upper()}] {float(res.get('audio_s', 0.0)):.2f}s audio | "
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
