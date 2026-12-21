#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline integrity, Variant-B Binary SDK purity, SHA-256, security/purity,
markdown-link, dash-purity, LICENSE patent lock, certificate cross-check,
and Python syntax verifier for Nondual-Observer/cohere-transcribe-2-cuckoo (0 GPU required).
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SKIP_ROOTS = {".git", "weights", ".venv", "venv"}
TEXT_EXTS = {".md", ".py", ".txt", ".json", ".cff", ".h"}
BANNED_KERNEL_AND_BIN_EXTS = {".cpp", ".cu", ".cuh", ".mm", ".metal", ".hpp", ".inl", ".dylib", ".so", ".dll"}
REQUIRED_FROZEN_HEADERS = (
    "sph_format.h",
    "sph_gpu.h",
    "sph_moe_kv.h",
    "sph_reader.h",
    "sph_runtime.h",
    "sph_simd.h",
)
EXPECTED_COHERE_2B_BYTES = 1147592951
EXPECTED_COHERE_2B_SHA256 = "3f7dd210c76ac28e52a19c15dc8001c10671b35c5a1748dcc780ca83e5d24dc1"
EXPECTED_COHERE_NANO_BYTES = 288445175
EXPECTED_COHERE_NANO_SHA256 = "55d087b38e4f26601f7ffc52c3a16f3262a93f63a9e5efbc9025b25247e66818"

FORBIDDEN_OPSEC_ALL = [
    "/" + "Users/",
    "/" + "Volumes/",
    "igorzhuk",
    "nondual.observer@",
    "@gmail.com",
    "@yandex.",
    "__pycache__",
    "58_HuggingFace_Repository_",
]
EN_DASH_OUTSIDE_RANGE_RE = re.compile(r"(?<!\d\s)(?<!\d)\u2013|\u2013(?!\s*\d)")
FORBIDDEN_PUBLIC_CODE_AND_DOCS = ["[METH-", "[PAT-"]
FORBIDDEN_EN = ["\u0422\u041d\u0420"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_frozen_sdk_file(rel_parts: tuple[str, ...]) -> bool:
    if len(rel_parts) >= 3 and rel_parts[0] == "include" and rel_parts[1] == "sph" and rel_parts[-1].endswith(".h"):
        return True
    if rel_parts == ("python", "cuckoo_engine.py"):
        return True
    return False


def main() -> int:
    fails: list[str] = []

    if (ROOT / "build").exists():
        fails.append("Found build/ artifacts inside showcase repo")
    for p in sorted(ROOT.rglob("*")):
        rel_parts = p.relative_to(ROOT).parts
        if rel_parts and rel_parts[0] in SKIP_ROOTS:
            continue
        if p.is_dir():
            if p.name == "__pycache__":
                fails.append(f"Found __pycache__: {p.relative_to(ROOT)}")
            continue
        if p.name == ".DS_Store" or p.name.startswith("._"):
            fails.append(f"Found OS junk file: {p.relative_to(ROOT)}")
        if p.suffix.lower() in BANNED_KERNEL_AND_BIN_EXTS:
            fails.append(f"Disallowed kernel source or native binary in Variant-B repo: {p.relative_to(ROOT)}")
        if p.stat().st_size >= 100 * 1024 * 1024:
            fails.append(f"File exceeds 100 MB: {p.relative_to(ROOT)}")

    for hname in REQUIRED_FROZEN_HEADERS:
        if not (ROOT / "include" / "sph" / hname).is_file():
            fails.append(f"Missing frozen C11 header: include/sph/{hname}")
    sdk_py = ROOT / "python" / "cuckoo_engine.py"
    if not sdk_py.is_file():
        fails.append("Missing python/cuckoo_engine.py")
    else:
        try:
            from python import cuckoo_engine as sdk
            sdk.verify_abi_constants_against_header(ROOT / "include" / "sph" / "sph_format.h")
            sdk._verify_abi_struct_sizes()
        except Exception as exc:
            fails.append(f"C11 ABI parity check failed: {exc}")

    sums_p = ROOT / "SHA256SUMS.txt"
    checked_sums = 0
    if not sums_p.exists():
        fails.append("Missing SHA256SUMS.txt")
    else:
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            exp_h, rel = line.split(None, 1)
            rel = rel.strip()
            fp = ROOT / rel
            if not fp.exists():
                fails.append(f"Missing hashed file: {rel}")
                continue
            got = sha256_file(fp)
            if got != exp_h:
                fails.append(f"SHA256 mismatch for {rel}: {got} != {exp_h}")
            checked_sums += 1

    man_p = ROOT / "verification" / "SHA256_MANIFEST.json"
    if not man_p.exists():
        fails.append("Missing verification/SHA256_MANIFEST.json")
    else:
        man = json.loads(man_p.read_text(encoding="utf-8"))
        mfiles = man.get("files") or man.get("files_sha256") or {}
        if not mfiles:
            fails.append("Empty files dictionary in verification/SHA256_MANIFEST.json")
        for rel, entry in sorted(mfiles.items()):
            fp = ROOT / rel
            if not fp.exists():
                fails.append(f"Missing manifest file: {rel}")
                continue
            exp_h = entry["sha256"] if isinstance(entry, dict) else str(entry)
            got = sha256_file(fp)
            if got != exp_h:
                fails.append(f"Manifest SHA256 mismatch for {rel}: {got} != {exp_h}")
            if isinstance(entry, dict) and "size_bytes" in entry and fp.stat().st_size != int(entry["size_bytes"]):
                fails.append(f"Manifest size mismatch for {rel}: {fp.stat().st_size} != {entry['size_bytes']}")

    lic_p = ROOT / "LICENSE"
    if not lic_p.exists():
        fails.append("Missing LICENSE file")
    else:
        if "No patent license is granted for commercial use." not in lic_p.read_text(encoding="utf-8"):
            fails.append("Missing patent reservation sentence in LICENSE")

    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    text_checked = md_checked = 0
    for fp in sorted(ROOT.rglob("*")):
        rel_parts = fp.relative_to(ROOT).parts
        if rel_parts and rel_parts[0] in SKIP_ROOTS:
            continue
        if not fp.is_file() or fp.suffix.lower() not in TEXT_EXTS or fp.name == "verify_repo_integrity.py":
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        rel = str(fp.relative_to(ROOT))
        frozen = _is_frozen_sdk_file(rel_parts)
        text_checked += 1
        for tok in FORBIDDEN_OPSEC_ALL:
            if tok in txt:
                fails.append(f"Forbidden token {tok!r} in {rel}")
        if not frozen:
            if "\u2014" in txt:
                fails.append(f"Disallowed em-dash in {rel}")
            for ln_no, ln_txt in enumerate(txt.splitlines(), 1):
                if EN_DASH_OUTSIDE_RANGE_RE.search(ln_txt) and not ln_txt.lstrip().startswith("|"):
                    fails.append(f"Disallowed en-dash outside numeric range at {rel}:{ln_no}")
        for tok in FORBIDDEN_PUBLIC_CODE_AND_DOCS:
            if tok in txt:
                fails.append(f"Internal tag leak {tok!r} in {rel}")
        if fp.suffix == ".md":
            md_checked += 1
            if "_RU" not in fp.name:
                for tok in FORBIDDEN_EN:
                    if tok in txt:
                        fails.append(f"Forbidden Cyrillic token in EN doc {rel}")
            for m in link_re.finditer(txt):
                tgt = m.group(1).strip()
                if tgt.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                tgt_path = tgt.split("#", 1)[0]
                if not tgt_path:
                    continue
                if not (fp.parent / tgt_path).resolve().exists():
                    fails.append(f"Broken relative link {tgt!r} in {rel}")

    py_files = [
        p for p in sorted(ROOT.rglob("*.py"))
        if not (p.relative_to(ROOT).parts and p.relative_to(ROOT).parts[0] in SKIP_ROOTS)
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        for i, pyf in enumerate(py_files):
            try:
                py_compile.compile(str(pyf), cfile=str(Path(tmpdir) / f"chk_{i}.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                fails.append(f"Syntax error in {pyf.relative_to(ROOT)}: {exc}")

    cert_p = ROOT / "verification" / "self_reported_metrics.json"
    if not cert_p.exists():
        fails.append("Missing verification/self_reported_metrics.json")
    else:
        cert = json.loads(cert_p.read_text(encoding="utf-8"))
        art = cert.get("artifact", {})
        if art.get("size_bytes") != EXPECTED_COHERE_2B_BYTES or art.get("sha256") != EXPECTED_COHERE_2B_SHA256:
            fails.append("Invalid or stale Wave-1 2.15B artifact passport in self_reported_metrics.json")
        nano_art = cert.get("nano_artifact", {})
        if nano_art.get("size_bytes") != EXPECTED_COHERE_NANO_BYTES or nano_art.get("sha256") != EXPECTED_COHERE_NANO_SHA256:
            fails.append("Invalid or stale Wave-1 Nano artifact passport in self_reported_metrics.json")

    if fails:
        for f in fails:
            print(f"[FAIL] {f}")
        return 1
    print(
        f"[PASS] Repo integrity OK: {checked_sums} SHA-256 files, {text_checked} text files, "
        f"{md_checked} markdown docs, {len(py_files)} Python files, 6 frozen C11 headers, "
        f"0 kernel sources, and canonical Wave-1 checksums"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
