#!/usr/bin/env python3
"""Multi-port authenticated local HTTP relay for Stage 6 Concurrent 3-Arm S-LoRA Evaluation.

Listens on 4 local localhost ports simultaneously:
  - `base_port + 0` (e.g. 18891) -> forwards `/...` to `http://127.0.0.1:{tunnel_port}/arm1_ep2/...`
  - `base_port + 1` (e.g. 18892) -> forwards `/...` to `http://127.0.0.1:{tunnel_port}/arm2_lo_s12/...`
  - `base_port + 2` (e.g. 18893) -> forwards `/...` to `http://127.0.0.1:{tunnel_port}/arm3_slora/...`
  - `base_port + 3` (e.g. 18894) -> forwards `/...` to `http://127.0.0.1:{tunnel_port}/baseline_1lora/...`

Each GCP VM SSH session opens `-R 30011:127.0.0.1:18891 -R 30012:127.0.0.1:18892 -R 30013:127.0.0.1:18893`,
so all 3 arm rollout workers on BOTH GCP VMs talk concurrently to one shared Perlmutter S-LoRA cluster.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ARM_PORTS = (
    (0, "arm1_ep2"),
    (1, "arm2_lo_s12"),
    (2, "arm3_slora"),
    (3, "baseline_1lora"),
)


def make_handler(arm_name: str, upstream_port: int, token: str, wave_file: Path, log_fp, log_lock: threading.Lock):
    def current_wave() -> str:
        try:
            return wave_file.read_text(encoding="utf-8").strip() or "default"
        except OSError:
            return "default"

    class ArmRelayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _forward(self, data: bytes | None = None) -> None:
            if self.path not in {"/generate", "/health", "/v1/models", "/stats"}:
                self.send_error(404)
                return
            wtag = self.headers.get("X-G1-Wave-Tag") or current_wave()
            target_path = "/stats" if self.path == "/stats" else f"/{arm_name}{self.path}"
            req = Request(
                f"http://127.0.0.1:{upstream_port}{target_path}",
                data,
                {
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                    "X-G1-Wave-Tag": wtag,
                },
                method=self.command,
            )
            t0 = time.time()
            try:
                resp = urlopen(req, timeout=480)
            except HTTPError as err:
                resp = err
            except OSError as exc:
                self._record(t0, 502, len(data or b""), wtag, str(exc))
                self.send_error(502, "Perlmutter Stage 6 S-LoRA endpoint unavailable")
                return

            with resp:
                body = resp.read()
                status_code = resp.status
                ctype = resp.headers.get("Content-Type", "application/json")

            self._record(t0, status_code, len(data or b""), wtag, "")
            self.send_response(status_code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _record(self, begin: float, status: int, req_bytes: int, wtag: str, err: str) -> None:
            if self.path == "/generate" or status >= 500:
                rec = {
                    "arm": arm_name,
                    "wave_tag": wtag,
                    "start": round(begin, 3),
                    "end": round(time.time(), 3),
                    "relay_ms": round((time.time() - begin) * 1000.0, 1),
                    "status": status,
                    "req_bytes": req_bytes,
                }
                if err:
                    rec["error"] = err
                with log_lock:
                    log_fp.write(json.dumps(rec) + "\n")
                    log_fp.flush()

        def do_GET(self) -> None:
            self._forward()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = self.rfile.read(length) if length > 0 else b""
            self._forward(payload)

    return ArmRelayHandler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--token-file", required=True)
    p.add_argument("--log-file", required=True)
    p.add_argument("--wave-file", required=True)
    p.add_argument("--upstream-port", type=int, default=18886)
    p.add_argument("--listen-base-port", type=int, default=18891)
    args = p.parse_args()

    token = Path(args.token_file).read_text(encoding="utf-8").strip()
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = log_path.open("a", encoding="utf-8")
    log_lock = threading.Lock()
    wave_file = Path(args.wave_file)

    servers: list[ThreadingHTTPServer] = []
    threads: list[threading.Thread] = []
    for offset, arm_name in ARM_PORTS:
        port = args.listen_base_port + offset
        handler_cls = make_handler(arm_name, args.upstream_port, token, wave_file, log_fp, log_lock)
        srv = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
        srv.daemon_threads = True
        t = threading.Thread(target=srv.serve_forever, name=f"relay-{arm_name}", daemon=True)
        t.start()
        servers.append(srv)
        threads.append(t)
        print(f"[relay_stage6] Listening 127.0.0.1:{port} -> /{arm_name} (upstream 127.0.0.1:{args.upstream_port})", flush=True)

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        for s in servers:
            s.shutdown()


if __name__ == "__main__":
    main()
