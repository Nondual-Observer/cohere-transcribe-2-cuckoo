#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Dependency OpenAI-Compatible HTTP Server for Cohere Transcribe 2.0 Cuckoo (2.15B & Nano 456M).

Endpoints compatible with the OpenAI Python SDK and curl:
  - GET  /health
  - GET  /v1/models
  - POST /v1/audio/transcriptions  (response_format: json | text | verbose_json | srt | vtt;
                                    optional mode=clean|verbatim, pnc=true|false, vad=off|auto|energy|silero)

Example:
  python3 server_cohere.py --sph cohere_transcribe_2_cuckoo.sph --port 8000
  curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
       -F file=@sample.wav -F model=cohere-transcribe-2-cuckoo -F language=en
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import tempfile
import threading
import time
from email.parser import BytesParser
from email.policy import default as email_policy_default
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from engine.vad import format_srt, format_vtt, transcribe_with_vad
from run_cohere import SUPPORTED_LANGS, detect_best_backend, load_cohere

MODEL_IDS = (
    "cohere-transcribe-2-cuckoo",
    "cohere-transcribe-2-nano-cuckoo",
    "cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano",
    "whisper-1",
)


def parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Parse multipart/form-data using Python stdlib email.parser (zero external deps)."""
    if "multipart/form-data" not in (content_type or "").lower():
        raise ValueError("Content-Type must be multipart/form-data")
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_policy_default).parsebytes(header_bytes + body)
    if not msg.is_multipart():
        raise ValueError("Malformed multipart/form-data payload")

    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[str(name)] = (str(filename), payload)
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace").strip()
    return fields, files


def _safe_suffix(filename: str) -> str:
    ext = Path(filename or "audio.wav").suffix.lower()
    return ext if re.fullmatch(r"\.[a-z0-9]{1,8}", ext) else ".wav"


class CohereHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        model: Any,
        backend_name: str = "auto",
        default_mode: str = "verbatim",
        default_vad: str = "off",
        api_key: str | None = None,
        max_upload_bytes: int = 100 * 1024 * 1024,
        max_tokens: int = 512,
    ) -> None:
        super().__init__(server_address, CohereRequestHandler)
        self.model = model
        self.backend_name = backend_name
        self.default_mode = default_mode
        self.default_vad = default_vad
        self.api_key = api_key
        self.max_upload_bytes = max_upload_bytes
        self.max_tokens = max_tokens
        self.infer_lock = threading.Lock()
        self.started_at = int(time.time())


class CohereRequestHandler(BaseHTTPRequestHandler):
    server: CohereHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[HTTP] {self.address_string()} {format % args}", flush=True)

    def _send_bytes(self, status: int, data: bytes, content_type: str, *, close_conn: bool = False) -> None:
        if close_conn:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        if close_conn:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _send_json(self, status: int, obj: Any, *, close_conn: bool = False) -> None:
        self._send_bytes(
            status,
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
            close_conn=close_conn,
        )

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error", *, drain_post: bool = False) -> None:
        if drain_post:
            try:
                rem = min(int(self.headers.get("Content-Length", "0")), 16 * 1024 * 1024)
                while rem > 0:
                    chunk = self.rfile.read(min(65536, rem))
                    if not chunk:
                        break
                    rem -= len(chunk)
            except Exception:
                pass
        self._send_json(status, {"error": {"message": message, "type": err_type}}, close_conn=drain_post)

    def _check_auth(self, *, is_post: bool = False) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        if hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {expected}"):
            return True
        self._send_error_json(HTTPStatus.UNAUTHORIZED, "Invalid API key", "authentication_error", drain_post=is_post)
        return False

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/v1/health"):
            self._send_json(HTTPStatus.OK, {
                "status": "ok",
                "backend": self.server.backend_name,
                "default_mode": self.server.default_mode,
                "default_vad": self.server.default_vad,
                "models": list(MODEL_IDS),
            })
            return
        if not self._check_auth():
            return
        if path == "/v1/models":
            self._send_json(HTTPStatus.OK, {
                "object": "list",
                "data": [
                    {"id": mid, "object": "model", "created": self.server.started_at, "owned_by": "nondual-observer"}
                    for mid in MODEL_IDS
                ],
            })
            return
        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if not self._check_auth(is_post=True):
            return
        if path != "/v1/audio/transcriptions":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", drain_post=True)
            return

        try:
            clen = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length", drain_post=True)
            return
        if clen <= 0 or clen > self.server.max_upload_bytes:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"Payload size must be 1..{self.server.max_upload_bytes} bytes", drain_post=True)
            return

        body = self.rfile.read(clen)
        if len(body) < clen:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Incomplete request body")
            return
        try:
            fields, files = parse_multipart_form(self.headers.get("Content-Type", ""), body)
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        if "file" not in files:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing multipart field 'file'")
            return
        filename, raw = files["file"]
        if not raw:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Uploaded audio file is empty")
            return

        lang = (fields.get("language") or "auto").strip().lower()
        if lang not in SUPPORTED_LANGS:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Unsupported language: {lang!r}")
            return
        mode = (fields.get("mode") or self.server.default_mode).strip().lower()
        if mode not in ("clean", "verbatim"):
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid mode: {mode!r} (expected 'clean' or 'verbatim')")
            return
        resp_fmt = (fields.get("response_format") or "json").strip().lower()
        if resp_fmt not in ("json", "text", "verbose_json", "srt", "vtt"):
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Unsupported response_format: {resp_fmt!r}")
            return
        vad_mode = (fields.get("vad") or self.server.default_vad).strip().lower()
        if vad_mode not in ("off", "auto", "energy", "silero"):
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid vad: {vad_mode!r} (expected 'off', 'auto', 'energy', or 'silero')")
            return
        if resp_fmt in ("srt", "vtt") and vad_mode == "off":
            vad_mode = "energy"
        pnc = (fields.get("pnc", "true").strip().lower() not in ("0", "false", "no"))

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=_safe_suffix(filename), delete=False) as tf:
                tf.write(raw)
                tmp_path = Path(tf.name)
            with self.server.infer_lock:
                res = transcribe_with_vad(
                    self.server.model,
                    tmp_path,
                    vad_mode=vad_mode,
                    language=lang,
                    mode=mode,
                    pnc=pnc,
                    max_new_tokens=self.server.max_tokens,
                )
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid input: {exc}")
            return
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Transcription failed: {exc}", "server_error")
            return
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

        text = str(res.get("text", "")).strip()
        if resp_fmt == "text":
            self._send_bytes(HTTPStatus.OK, (text + "\n").encode("utf-8"), "text/plain; charset=utf-8")
        elif resp_fmt == "srt":
            self._send_bytes(HTTPStatus.OK, format_srt(res.get("segments") or []).encode("utf-8"), "text/plain; charset=utf-8")
        elif resp_fmt == "vtt":
            self._send_bytes(HTTPStatus.OK, format_vtt(res.get("segments") or []).encode("utf-8"), "text/vtt; charset=utf-8")
        elif resp_fmt == "verbose_json":
            tok_field = res.get("tokens", 0)
            n_toks = len(tok_field) if isinstance(tok_field, list) else int(tok_field)
            self._send_json(HTTPStatus.OK, {
                "task": "transcribe",
                "language": lang,
                "mode": mode,
                "vad_mode": res.get("vad_mode", vad_mode),
                "duration": round(float(res.get("audio_s", 0.0)), 4),
                "text": text,
                "segments": res.get("segments") or [],
                "infer_s": round(float(res.get("total_s", 0.0)), 5),
                "rtfx": round(float(res.get("rtfx", 0.0)), 2),
                "tokens": n_toks,
            })
        else:
            self._send_json(HTTPStatus.OK, {"text": text})


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP server for Cohere Transcribe 2.0 Cuckoo")
    ap.add_argument("--sph", default=None, help="Path to cohere_transcribe_2_cuckoo.sph (or Nano .sph)")
    ap.add_argument("--backend", choices=["auto", "metal", "cuda", "cpu"], default="auto")
    ap.add_argument("--threads", "-t", type=int, default=0)
    ap.add_argument("--lib-path", default=None, help="Optional explicit path to libsph_shared.{dylib,so,dll}")
    ap.add_argument("--asr-bin", default=None, help="Optional explicit path to cuckoo_asr binary")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mode", choices=["clean", "verbatim"], default="verbatim")
    ap.add_argument("--vad", choices=["off", "auto", "energy", "silero"], default="off")
    ap.add_argument("--api-key", default=os.environ.get("CUCKOO_API_KEY"))
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()
    if args.port < 0 or args.port > 65535:
        ap.error("--port must be in 0..65535")
    if args.max_tokens < 1 or args.max_tokens > 4096:
        ap.error("--max-tokens must be in 1..4096")

    resolved_backend = detect_best_backend() if args.backend == "auto" else args.backend
    model = load_cohere(
        args.sph,
        backend=resolved_backend,
        threads=args.threads,
        lib_path=args.lib_path,
        asr_bin=args.asr_bin,
    )
    srv = CohereHTTPServer(
        (args.host, args.port),
        model=model,
        backend_name=resolved_backend,
        default_mode=args.mode,
        default_vad=args.vad,
        api_key=args.api_key,
        max_tokens=args.max_tokens,
    )
    print(f"[SERVER] Cohere Transcribe 2.0 Cuckoo ({resolved_backend}) listening on http://{args.host}:{args.port} (mode={args.mode})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
