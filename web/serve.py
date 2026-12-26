"""Serve the in-browser demo locally, where the microphone works.

    python web/serve.py                       # then open http://localhost:8000
    python web/serve.py --audio my_calls/     # also list the .wav/.mp3 files in a folder as example recordings

The page needs onnxruntime-web's browser files; the first run downloads them (about 11 MB) into web/.ort/.
Models are served from src/nearfield/, wrapped as base64 .js files (the claude.ai frame refuses .onnx files).
"""
from __future__ import annotations

import argparse
import base64
import http.server
import json
import os
import urllib.request
from pathlib import Path

WEB = Path(__file__).resolve().parent
PKG = WEB.parent / "src" / "nearfield"
ORT_VERSION = "1.20.1"
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
ORT_DIR = WEB / ".ort"


def fetch_ort() -> None:
    ORT_DIR.mkdir(exist_ok=True)
    for f in ORT_FILES:
        p = ORT_DIR / f
        if not p.exists():
            url = f"https://cdn.jsdelivr.net/npm/onnxruntime-web@{ORT_VERSION}/dist/{f}"
            print("downloading", url)
            urllib.request.urlretrieve(url, p)


def model_file(name):
    if name == "silero_vad":                    # the speech check: the LiveKit Silero plugin's own model file
        import importlib.util                   # (located without importing the plugin, which must load on the main thread)
        spec = importlib.util.find_spec("livekit.plugins.silero")
        return Path(spec.submodule_search_locations[0]) / "resources" / "silero_vad.onnx"
    return PKG / f"{name}.onnx"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--audio", help="folder of example recordings (.wav, .mp3, .ogg, .flac)")
    a = ap.parse_args()
    fetch_ort()
    audio = Path(a.audio).resolve() if a.audio else None
    files = sorted(p.name for p in audio.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac"}) if audio else []

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kw):
            super().__init__(*args, directory=str(WEB), **kw)

        def translate_path(self, path):
            p = path.split("?")[0].split("#")[0]
            if p.startswith("/models/"):
                return str(PKG / os.path.basename(p))   # .js wrappers are answered in do_GET
            if p.startswith("/ort/"):
                return str(ORT_DIR / os.path.basename(p))
            if p.startswith("/audio/") and audio:
                return str(audio / os.path.basename(p))
            return super().translate_path(path)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p.startswith("/models/") and p.endswith(".js"):
                name = os.path.basename(p)[:-3]
                key = {"nearfield-v2.3.1": "nearfield", "primary-vad-v2": "head", "silero_vad": "silero"}.get(name)
                if key:
                    b64 = base64.b64encode(model_file(name).read_bytes()).decode()
                    body = f"(window.NF_MODELS=window.NF_MODELS||{{}}).{key}=\"{b64}\";\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/javascript")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
            if self.path.split("?")[0] == "/audio/list.json":
                body = json.dumps([{"file": f, "title": Path(f).stem, "sub": ""} for f in files]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

    H.extensions_map[".mjs"] = "text/javascript"
    H.extensions_map[".wasm"] = "application/wasm"
    print(f"http://localhost:{a.port}")
    http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
