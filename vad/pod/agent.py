"""Minimal token-authenticated HTTP command agent for a RunPod pod (reached through the HTTPS proxy)."""
import json, os, subprocess, threading, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

TOKEN = os.environ["AGENT_TOKEN"]
LOGS = "/workspace/logs"; os.makedirs(LOGS, exist_ok=True)
JOBS = {}

class H(BaseHTTPRequestHandler):
    def _ok(self, code=200, body=b"", ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def _auth(self):
        if self.headers.get("X-Token") != TOKEN:
            self._ok(403, b"no"); return False
        return True
    def log_message(self, *a): pass
    def do_GET(self):
        if not self._auth(): return
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/log":
            p = os.path.join(LOGS, q["id"] + ".log"); n = int(q.get("tail", 4000))
            data = open(p, "rb").read()[-n:] if os.path.exists(p) else b""
            j = JOBS.get(q["id"]); rc = j.poll() if j else None
            self._ok(200, json.dumps({"rc": rc, "running": j is not None and rc is None, "log": data.decode("utf8", "replace")}).encode())
        elif u.path == "/file":
            self._ok(200, open(q["path"], "rb").read(), "application/octet-stream")
        else:
            self._ok(200, b'{"alive":true}')
    def do_POST(self):
        if not self._auth(): return
        u = urlparse(self.path); n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n)
        if u.path == "/exec":
            r = json.loads(body); cmd = r["cmd"]
            if r.get("bg"):
                jid = r.get("id") or uuid.uuid4().hex[:8]
                f = open(os.path.join(LOGS, jid + ".log"), "ab")
                JOBS[jid] = subprocess.Popen(["bash", "-lc", cmd], stdout=f, stderr=subprocess.STDOUT, cwd="/workspace")
                self._ok(200, json.dumps({"id": jid}).encode())
            else:
                try:
                    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, timeout=r.get("timeout", 80), cwd="/workspace")
                    out = (p.stdout + p.stderr).decode("utf8", "replace")[-20000:]; rc = p.returncode
                except subprocess.TimeoutExpired as e:
                    out = "TIMEOUT"; rc = -1
                self._ok(200, json.dumps({"rc": rc, "out": out}).encode())
        elif u.path == "/file":
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            os.makedirs(os.path.dirname(q["path"]) or ".", exist_ok=True)
            mode = "ab" if q.get("append") else "wb"
            with open(q["path"], mode) as f: f.write(body)
            self._ok(200, b'{"ok":true}')

ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
