"""Local web app.

    python -m boneage.app        then open http://127.0.0.1:8770
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import torch

from .analyse import Analyser
from .bones import GUIDE_ID
from .preprocess import read_grey

PAGE = Path(__file__).with_name("app.html")
# Start screen only: a training film of a boy. X-rays are not in the repo, so it may be missing.
EXAMPLE = Path("data/raw/rsna/boneage-training-dataset/boneage-training-dataset") / f"{GUIDE_ID}.png"
LIMIT = 40 << 20


def make_server(analyse, port):
    lock, example = threading.Lock(), {}

    class H(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/example" and EXAMPLE.exists():
                with lock:
                    if not example:
                        r = analyse(read_grey(EXAMPLE), True)
                        example.update(image=r["image"], heat=r.get("heat"))
                return self.reply(200, example)
            self.reply(404, {"error": "Not found."})

        def refuse(self, code, text):
            # Read what is still arriving, or Windows drops the connection and the reason is lost.
            left = min(int(self.headers.get("Content-Length") or 0), 20 * LIMIT)
            while left > 0 and (got := len(self.rfile.read(min(left, 1 << 20)))):
                left -= got
            self.reply(code, {"error": text})

        def do_POST(self):
            m = re.fullmatch(r"/api/analyse\?sex=(auto|male|female)", self.path)
            # This content type cannot be sent by another website without permission.
            if not m or self.headers.get("Content-Type") != "application/octet-stream":
                return self.refuse(404, "Not found.")
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 < size <= LIMIT:
                return self.refuse(413, "The file is empty or larger than 40 MB.")
            film = cv2.imdecode(np.frombuffer(self.rfile.read(size), np.uint8), cv2.IMREAD_GRAYSCALE)
            if film is None:
                return self.reply(400, {"error": "This file could not be read. Use a PNG or JPEG image."})
            try:
                with lock:
                    r = analyse(film, None if m[1] == "auto" else m[1] == "male")
            except ValueError as e:
                return self.reply(400, {"error": f"This image cannot be analysed: {e}."})
            self.reply(200, r)

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), H)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--landmarks", default="runs/landmarks_r2/best.pt")
    p.add_argument("--perbone", default="runs/perbone_v2s")
    p.add_argument("--wholehand", nargs="*", default=["runs/convnext_640", "runs/v2s_plus"],
                   help="the main age is the average of these; this pair was chosen on validation (runs/final/choice.json)")
    p.add_argument("--sex", default="runs/sex_final/choice.json")
    p.add_argument("--device", default="cpu", help="cpu keeps the GPU free")
    p.add_argument("--port", type=int, default=8770)
    a = p.parse_args()
    torch.set_num_threads(8)
    s = make_server(Analyser(a.landmarks, a.perbone, a.wholehand, a.device, a.sex), a.port)
    print(f"open http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    s.serve_forever()


if __name__ == "__main__":
    main()
