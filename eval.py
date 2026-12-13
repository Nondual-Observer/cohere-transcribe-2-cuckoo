#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible Open ASR Leaderboard v1.18.2 Evaluation Script for Cohere Transcribe 2.0 Cuckoo.

Follows the exact official Hugging Face Open ASR Leaderboard v1.18.2 and Cohere PR #325 protocol:
  - transcript_mode = 'clean' for `spgispeech`, 'verbatim' for all other 8 splits
  - official `huggingface/open_asr_leaderboard` `EnglishTextNormalizer` + `remove_brackets()`
  - official `kaldialign.edit_distance(..., merge_compounds=True)` compound-word WER scoring
  - Earnings-22 chunked `parent_id` concatenation (`merge_chunked_manifest`) prior to WER scoring
  - 5-gram repetition loop and healthy max-token cutoff auditing

Quickstart:
  python3 eval.py --sph cohere_transcribe_2_cuckoo.sph --splits voxpopuli_aa --backend auto
  python3 eval.py --sph cohere_transcribe_2_cuckoo.sph --splits all --out-dir ./eval_out
  python3 eval.py --score-only ./eval_out
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from run_cohere import load_cohere

VCB_REV = "bef2824f83ef1c796f3e79731a3b0741708730df"
ALL_OPEN_ASR_SPLITS = (
    "voxpopuli_aa",
    "earnings22_aa_chunked",
    "urgent2024",
    "urgent2024_clean",
    "monsoon_en_in",
    "voice_code_bench",
    "ami_cleaned",
    "gigaspeech_cleaned",
    "spgispeech",
)
PUBLIC_7_LEADERBOARD_SPLITS = (
    "ami_cleaned",
    "earnings22_aa_chunked",
    "gigaspeech_cleaned",
    "spgispeech",
    "urgent2024",
    "monsoon_en_in",
    "voxpopuli_aa",
)


def get_text_field(rec: dict[str, Any]) -> str:
    for k in ("text", "sentence", "normalized_text", "transcript", "transcription"):
        if k in rec and rec[k] is not None:
            return str(rec[k])
    return ""


def remove_brackets(text: str) -> str:
    """Match huggingface/open_asr_leaderboard/normalizer/eval_utils.py remove_brackets()."""
    return (text or "").replace("(", " ").replace(")", " ")


def normalize_open_asr_text(text: str, normalizer: Any) -> str:
    return " ".join(normalizer(remove_brackets(text)).split())


def rep_5gram_pct(text: str) -> float:
    words = re.findall(r"\S+", (text or "").lower())
    if len(words) < 10:
        return 0.0
    grams = [tuple(words[i : i + 5]) for i in range(len(words) - 4)]
    cnts = Counter(grams)
    return round(100.0 * sum(c - 1 for c in cnts.values() if c >= 2) / max(1, len(grams)), 2)


def detect_loop(text: str) -> bool:
    if rep_5gram_pct(text) >= 25.0:
        return True
    words = re.findall(r"\S+", (text or "").lower())[-400:]
    for k in (2, 3, 4):
        if len(words) < k * 5:
            continue
        for off in range(k):
            chunks = [" ".join(words[i : i + k]) for i in range(off, len(words) - k + 1, k)]
            run = 1
            for i in range(1, len(chunks)):
                run = (run + 1) if chunks[i] == chunks[i - 1] else 1
                if run >= 5:
                    return True
    return False


def _compound_dp_py(r: list[str], h: list[str]) -> tuple[int, int, int, int]:
    """Zero-dependency pure-Python DP matching kaldialign edit_distance(..., merge_compounds=True)."""
    m, n = len(r), len(h)
    inf = m + n + 5
    # Tuple (total_err, sub, ins, del) minimized lexicographically on total_err
    dp: list[list[tuple[int, int, int, int]]] = [[(inf, 0, 0, 0)] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = (0, 0, 0, 0)
    for i in range(1, m + 1):
        dp[i][0] = (i, 0, 0, i)
    for j in range(1, n + 1):
        dp[0][j] = (j, 0, j, 0)
    for i in range(1, m + 1):
        ri = r[i - 1]
        for j in range(1, n + 1):
            hj = h[j - 1]
            if ri == hj:
                best = dp[i - 1][j - 1]
            else:
                t_sub = dp[i - 1][j - 1]
                c_sub = (t_sub[0] + 1, t_sub[1] + 1, t_sub[2], t_sub[3])
                t_del = dp[i - 1][j]
                c_del = (t_del[0] + 1, t_del[1], t_del[2], t_del[3] + 1)
                t_ins = dp[i][j - 1]
                c_ins = (t_ins[0] + 1, t_ins[1], t_ins[2] + 1, t_ins[3])
                best = min((c_sub, c_del, c_ins), key=lambda x: x[0])
            # Zero-cost multi-word compound merges (2-to-1 and 3-to-1 on either side)
            for kr in (2, 3):
                if i >= kr and "".join(r[i - kr : i]) == hj:
                    cand = dp[i - kr][j - 1]
                    if cand[0] < best[0]:
                        best = cand
            for kh in (2, 3):
                if j >= kh and ri == "".join(h[j - kh : j]):
                    cand = dp[i - 1][j - kh]
                    if cand[0] < best[0]:
                        best = cand
            dp[i][j] = best
    _, sub, ins, dele = dp[m][n]
    return sub, ins, dele, m


def word_ops(ref_s: str, hyp_s: str, *, merge_compounds: bool = True) -> tuple[int, int, int, int]:
    """
    Compute (sub, ins, del, n_ref) matching official Open ASR Leaderboard `eval_utils.score_manifest`
    (`kaldialign.edit_distance(..., merge_compounds=True)` when available, else exact pure-Python compound DP).
    """
    r = ref_s.split()
    h = hyp_s.split()
    if not r:
        return 0, len(h), 0, 0
    if not h:
        return 0, 0, len(r), len(r)
    if merge_compounds:
        try:
            import kaldialign  # type: ignore

            ed = kaldialign.edit_distance(r, h, merge_compounds=True)
            return int(ed["sub"]), int(ed["ins"]), int(ed["del"]), int(ed["ref_len"])
        except ImportError:
            return _compound_dp_py(r, h)
    try:
        import jiwer

        out = jiwer.process_words(" ".join(r), " ".join(h))
        n_ref = int(out.hits + out.substitutions + out.deletions)
        return int(out.substitutions), int(out.insertions), int(out.deletions), n_ref
    except ImportError:
        m, n = len(r), len(h)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if r[i - 1] == h[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])
        i, j = m, n
        sub = ins = dele = 0
        while i > 0 or j > 0:
            if i > 0 and j > 0 and r[i - 1] == h[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
                i -= 1; j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
                sub += 1; i -= 1; j -= 1
            elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                dele += 1; i -= 1
            else:
                ins += 1; j -= 1
        return sub, ins, dele, m


def _active_scorer_name() -> str:
    try:
        import kaldialign  # noqa: F401
        return "kaldialign_merge_compounds"
    except ImportError:
        return "pure_python_merge_compounds"


def score_flat_records(rows: list[dict[str, Any]], normalizer: Any) -> dict[str, Any]:
    ts = ti = td = tr = 0
    for r in rows:
        ref_m = normalize_open_asr_text(str(r["text"]), normalizer)
        hyp_m = normalize_open_asr_text(str(r["pred_text"]), normalizer)
        if not ref_m or ref_m == "ignore time segment in scoring":
            continue
        s, i_, d_, nr = word_ops(ref_m, hyp_m, merge_compounds=True)
        ts += s; ti += i_; td += d_; tr += nr
    return {
        "wer": round(100.0 * (ts + ti + td) / max(1, tr), 2),
        "sub": round(100.0 * ts / max(1, tr), 2),
        "del": round(100.0 * td / max(1, tr), 2),
        "ier": round(100.0 * ti / max(1, tr), 2),
        "n_ref": tr,
        "scorer": _active_scorer_name(),
    }


def score_chunked_records(rows: list[dict[str, Any]], normalizer: Any) -> dict[str, Any]:
    """Merge Earnings-22 chunked predictions by parent_id ordered by chunk_index before WER scoring."""
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pid[str(r["parent_id"])].append(r)
    merged_rows = []
    for pid, chs in by_pid.items():
        chs.sort(key=lambda x: int(x["chunk_index"]))
        merged_rows.append({
            "id": pid,
            "text": chs[0]["text"],
            "pred_text": " ".join(str(c["pred_text"]) for c in chs),
        })
    sc = score_flat_records(merged_rows, normalizer)
    sc["n_parents"] = len(by_pid)
    return sc


def load_english_normalizer(lb_dir: Path) -> Any:
    if not (lb_dir / "normalizer").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/huggingface/open_asr_leaderboard.git", str(lb_dir)],
            check=True,
        )
    if str(lb_dir) not in sys.path:
        sys.path.insert(0, str(lb_dir))
    from normalizer import EnglishTextNormalizer

    return EnglishTextNormalizer()


def decode_audio_any(audio_obj: Any) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    if isinstance(audio_obj, (str, Path)):
        arr, sr = sf.read(str(audio_obj), dtype="float32")
    elif isinstance(audio_obj, dict):
        if audio_obj.get("array") is not None:
            arr = np.asarray(audio_obj["array"], dtype=np.float32)
            sr = int(audio_obj.get("sampling_rate") or 16000)
        elif audio_obj.get("bytes") is not None:
            try:
                arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
            except Exception:
                p = subprocess.run(
                    ["ffmpeg", "-nostdin", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"],
                    input=audio_obj["bytes"],
                    capture_output=True,
                    check=True,
                )
                return np.ascontiguousarray(np.frombuffer(p.stdout, dtype="<i2").astype(np.float32) / 32768.0)
        elif audio_obj.get("path"):
            arr, sr = sf.read(audio_obj["path"], dtype="float32")
        else:
            raise ValueError(f"Unsupported audio dict keys: {list(audio_obj.keys())}")
    else:
        raise ValueError(f"Unsupported audio object type: {type(audio_obj)}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 2:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    elif arr.ndim > 2:
        arr = arr.mean(axis=-1).reshape(-1)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)


def load_split(name: str, *, streaming: bool = False) -> tuple[str, Any, bool]:
    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download

    mode = "clean" if name == "spgispeech" else "verbatim"
    if name in ("ami_cleaned", "voxpopuli_aa", "urgent2024", "urgent2024_clean", "gigaspeech_cleaned", "spgispeech"):
        cfg = "voxpopuli_cleaned_aa" if name == "voxpopuli_aa" else name
        ds = load_dataset("hf-audio/open-asr-leaderboard", cfg, split="test", streaming=streaming).cast_column("audio", Audio(decode=False))
        return mode, ds, False
    if name == "monsoon_en_in":
        ds = load_dataset("VoiceArena/Monsoon_en_IN_test", split="test", streaming=streaming).cast_column("audio", Audio(decode=False))
        return mode, ds, False
    if name == "earnings22_aa_chunked":
        parent = load_dataset("ArtificialAnalysis/Earnings22-Cleaned-AA", split="test")
        if "audio" in parent.column_names:
            parent = parent.remove_columns(["audio"])
        parent_txt = {ex["id"]: get_text_field(ex) for ex in parent}
        ds = load_dataset("ArtificialAnalysis/Earnings22-Cleaned-AA-chunked", split="test")
        if "audio" in ds.column_names:
            ds = ds.remove_columns(["audio"])
        root = Path(snapshot_download("ArtificialAnalysis/Earnings22-Cleaned-AA-chunked", repo_type="dataset", allow_patterns=["audio/*"]))
        rows = [
            {
                "id": ex.get("id", ex["file_name"]),
                "parent_id": ex["parent_id"],
                "chunk_index": int(ex["chunk_index"]),
                "audio": str(root / "audio" / ex["file_name"]),
                "text": parent_txt[ex["parent_id"]],
            }
            for ex in ds
        ]
        return mode, rows, True
    if name == "voice_code_bench":
        root = Path(snapshot_download("besimple-ai/voice-code-bench", repo_type="dataset", revision=VCB_REV, allow_patterns=["data/metadata.jsonl", "data/audio/*.wav"]))
        rows = []
        for ln in (root / "data/metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            rows.append({
                "id": d["audio_id"],
                "audio_id": d["audio_id"],
                "audio": str(root / "data" / d["file_name"]),
                "text": d["transcripts"]["acoustic"],
            })
        return mode, rows, False
    raise ValueError(f"Unknown split: {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Open ASR Leaderboard v1.18.2 evaluator for Cohere Transcribe 2.0 Cuckoo")
    ap.add_argument("--sph", default=None, help="Path to cohere_transcribe_2_cuckoo.sph (or Nano .sph)")
    ap.add_argument("--backend", choices=["auto", "mlx", "cuda", "cpu"], default="auto")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--splits", default="voxpopuli_aa", help="Comma-separated split names or 'all'")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap per split (0 = full 100%% split)")
    ap.add_argument("--streaming", action="store_true", help="Stream Hugging Face dataset shards without caching full audio on disk")
    ap.add_argument("--out-dir", default="./eval_results")
    ap.add_argument("--score-only", default=None, help="Re-score existing .jsonl directory offline without running inference")
    ap.add_argument("--lb-dir", default="./.open_asr_leaderboard_ref")
    args = ap.parse_args()

    normalizer = load_english_normalizer(Path(args.lb_dir))
    if _active_scorer_name() != "kaldialign_merge_compounds":
        print(
            "[INFO] `kaldialign` is not installed; using built-in exact compound-word DP scorer "
            "(install `pip install kaldialign` for faster C++ scoring).",
            file=sys.stderr,
        )

    if args.score_only:
        sdir = Path(args.score_only)
        summaries: dict[str, Any] = {}
        for jp in sorted(sdir.glob("*.jsonl")):
            sp = jp.stem
            rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not rows:
                continue
            is_chunked = ("parent_id" in rows[0])
            sc = score_chunked_records(rows, normalizer) if is_chunked else score_flat_records(rows, normalizer)
            summaries[sp] = {"split": sp, "n": len(rows), **sc}
            print(f"[{sp}] n={len(rows)} | WER={sc['wer']:.2f}% ({sc['scorer']})")
        if all(k in summaries for k in PUBLIC_7_LEADERBOARD_SPLITS):
            avg7 = round(sum(summaries[k]["wer"] for k in PUBLIC_7_LEADERBOARD_SPLITS) / 7.0, 2)
            summaries["public_7_split_average_wer"] = avg7
            print(f"[7-SPLIT PUBLIC LEADERBOARD AVG] {avg7:.2f}%")
        (sdir / "RESCORED_SUMMARY.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.backend in ("auto", "mlx") and sys.platform == "darwin":
        try:
            import mlx.core as _mx
            _mx.set_cache_limit(512 * 1024 * 1024)
        except Exception:
            pass
    model = load_cohere(args.sph, backend=args.backend, device=args.device, threads=args.threads)

    splits = list(ALL_OPEN_ASR_SPLITS) if args.splits.strip().lower() == "all" else [s.strip() for s in args.splits.split(",") if s.strip()]
    summaries = {}

    for sp in splits:
        mode, ds, is_chunked = load_split(sp, streaming=bool(args.streaming))
        n_total = None
        if not args.streaming:
            n_total = len(ds) if args.limit <= 0 else min(len(ds), args.limit)
        elif args.limit > 0:
            n_total = args.limit
        rows_out: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        last_pulse = t0
        out_jsonl = out_dir / f"{sp}.jsonl"
        it = (ds[i] for i in range(n_total)) if (not args.streaming and n_total is not None) else iter(ds)
        with out_jsonl.open("w", encoding="utf-8") as fout:
            for idx, ex in enumerate(it):
                if args.limit > 0 and idx >= args.limit:
                    break
                ref_raw = get_text_field(ex)
                ref_norm = normalize_open_asr_text(ref_raw, normalizer)
                if sp != "voice_code_bench" and (not ref_norm or ref_norm == "ignore time segment in scoring"):
                    continue
                wav = decode_audio_any(ex["audio"])
                res = model.transcribe(wav, language="en", mode=mode, pnc=True, max_new_tokens=512)
                hyp_raw = str(res.get("text", "")).strip()
                tok_field = res.get("tokens", 0)
                n_toks = len(tok_field) if isinstance(tok_field, list) else int(tok_field)
                n_chunks = max(1, int(res.get("chunks", 1)))
                is_loop = detect_loop(hyp_raw)
                is_cut = (n_toks >= 512 * n_chunks) and (not is_loop)
                rec: dict[str, Any] = {
                    "idx": idx, "id": str(ex.get("id", idx)),
                    "text": ref_raw, "pred_text": hyp_raw,
                    "audio_s": round(float(res["audio_s"]), 4),
                    "infer_s": round(float(res["total_s"]), 5),
                    "tokens": n_toks, "loop": is_loop, "healthy_cutoff": is_cut, "mode": mode,
                }
                if is_chunked:
                    rec["parent_id"] = ex["parent_id"]
                    rec["chunk_index"] = int(ex["chunk_index"])
                rows_out.append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                now = time.perf_counter()
                if (now - last_pulse) >= 45.0:
                    done_a = sum(float(r["audio_s"]) for r in rows_out)
                    done_t = sum(float(r["infer_s"]) for r in rows_out)
                    prog = f"{idx + 1}/{n_total} ({100.0 * (idx + 1) / max(1, n_total):.1f}%)" if n_total else f"{idx + 1} (streaming)"
                    print(
                        f"  [{sp}] {prog} | {done_a / max(done_t, 1e-9):.1f}x RT | {now - t0:.0f}s",
                        flush=True,
                    )
                    last_pulse = now

        sc = score_chunked_records(rows_out, normalizer) if is_chunked else score_flat_records(rows_out, normalizer)
        tot_a = sum(float(r["audio_s"]) for r in rows_out)
        tot_t = sum(float(r["infer_s"]) for r in rows_out)
        summary = {
            "split": sp, "mode": mode, "n": len(rows_out), **sc,
            "loops": sum(1 for r in rows_out if r["loop"]),
            "cuts": sum(1 for r in rows_out if r["healthy_cutoff"]),
            "audio_h": round(tot_a / 3600.0, 3),
            "rtfx": round(tot_a / max(tot_t, 1e-9), 2),
            "wall_m": round((time.perf_counter() - t0) / 60.0, 2),
        }
        summaries[sp] = summary
        (out_dir / f"{sp}.DONE").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[{sp}] WER={summary['wer']:.2f}% ({sc['scorer']}) | {summary['rtfx']:.2f}x RT | loops={summary['loops']} cuts={summary['cuts']}", flush=True)

    if all(k in summaries for k in PUBLIC_7_LEADERBOARD_SPLITS):
        summaries["public_7_split_average_wer"] = round(
            sum(summaries[k]["wer"] for k in PUBLIC_7_LEADERBOARD_SPLITS) / 7.0, 2
        )
    (out_dir / "SUMMARY.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
