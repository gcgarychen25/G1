"""Authenticated HTTP relay between GCP SSH reverse tunnel and Perlmutter S-LoRA router."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
import re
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
reject_invalid_keys = os.environ.get("G1_REJECT_INVALID_KEYS", "0") == "1"

_BAD_KEYS_RE = re.compile(r"<parameter=keys>\s*\[[^\]]*\"[^\"]*click[^\"]*\"", re.I | re.S)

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
            response = urlopen(request, timeout=480)
        except HTTPError as error:
            response = error
        except OSError:
            self.record(begin, 502, data)
            self.send_error(502, "Perlmutter inference endpoint unavailable")
            return
        with response:
            body = response.read()
            status_code = response.status
            ctype = response.headers.get("Content-Type", "application/json")

        # Opt-in teacher-harvest rejection sampling: if model emitted fatal keys=["shift","click"]
        # or keys=["ctrl","click"], resample up to 4 times at T=0.8 on the identical prompt.
        if (
            reject_invalid_keys
            and self.path == "/generate"
            and status_code == 200
            and data
        ):
            try:
                resp_obj = json.loads(body.decode("utf-8"))
                gen_txt = str(resp_obj.get("text") or "")
            except Exception:
                gen_txt = ""
            if _BAD_KEYS_RE.search(gen_txt):
                try:
                    req_obj = json.loads(data.decode("utf-8"))
                except Exception:
                    req_obj = None
                if isinstance(req_obj, dict):
                    for retry_idx in range(1, 5):
                        sp = dict(req_obj.get("sampling_params") or {})
                        sp["temperature"] = round(0.75 + 0.1 * (retry_idx - 1), 2)
                        sp["top_p"] = 0.95
                        retry_payload = json.dumps({**req_obj, "sampling_params": sp}).encode("utf-8")
                        r_req = Request(
                            f"http://127.0.0.1:{upstream_port}{self.path}",
                            retry_payload,
                            {"Authorization": "Bearer " + token, "Content-Type": "application/json"},
                            method=self.command,
                        )
                        try:
                            with urlopen(r_req, timeout=480) as r_resp:
                                r_body = r_resp.read()
                                if r_resp.status == 200:
                                    r_txt = str(json.loads(r_body.decode("utf-8")).get("text") or "")
                                    body = r_body
                                    if not _BAD_KEYS_RE.search(r_txt):
                                        break
                        except Exception:
                            break

        self.record(begin, status_code, data)
        self.send_response(status_code)
        self.send_header("Content-Type", ctype)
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
