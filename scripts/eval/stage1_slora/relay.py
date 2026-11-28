"""Authenticated HTTP relay between GCP SSH reverse tunnel and Perlmutter S-LoRA router."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

token = Path(sys.argv[1]).read_text().strip()
log_path = Path(sys.argv[2])
arm_file = Path(sys.argv[3])
upstream_port = int(sys.argv[4]) if len(sys.argv) > 4 else 18227
listen_port = int(sys.argv[5]) if len(sys.argv) > 5 else 18228

log = log_path.open("a")
lock = threading.Lock()


def current_arm() -> str:
    try:
        return arm_file.read_text().strip() or "unknown"
    except OSError:
        return "unknown"


class Relay(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def forward(self, data=None):
        if self.path not in {"/generate", "/health", "/v1/models", "/stats"}:
            self.send_error(404)
            return
        request = Request(
            f"http://127.0.0.1:{upstream_port}{self.path}",
            data,
            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
            method=self.command,
        )
        begin = time.time()
        try:
            response = urlopen(request, timeout=300)
        except HTTPError as error:
            response = error
        except OSError:
            self.record(begin, 502, data)
            self.send_error(502, "Perlmutter inference endpoint unavailable")
            return
        with response:
            body = response.read()
            self.record(begin, response.status, data)
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def record(self, begin, status, data):
        if self.path == "/generate":
            with lock:
                print(json.dumps({
                    "arm": current_arm(),
                    "start": begin,
                    "end": time.time(),
                    "status": status,
                    "bytes": len(data or b""),
                }), file=log, flush=True)

    def do_GET(self):
        self.forward()

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 40_000_000:
            self.send_error(413)
            return
        self.forward(self.rfile.read(size))


ThreadingHTTPServer(("127.0.0.1", listen_port), Relay).serve_forever()
