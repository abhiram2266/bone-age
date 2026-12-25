"""Browser tool for marking the 13 growth plates.

    python -m boneage.annotate        then open http://127.0.0.1:8765
"""
import argparse
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from .bones import BONES, GUIDE_ID, GUIDE_POINTS, KEYS

PAGE = Path(__file__).with_name("annotate.html")


def choose(train: pd.DataFrame, n: int, seed: int = 0):
    """Ids spread evenly over sex and age, interleaved so any prefix is balanced too."""
    d = train.sample(frac=1, random_state=seed)
    d = d.assign(band=(d["age"] // 24).clip(0, 8))
    d["turn"] = d.groupby(["band", "male"]).cumcount()
    return d.sort_values(["turn", "band", "male"])["id"].astype(str).head(n).tolist()


def valid(rec, size=640):
    if not isinstance(rec, dict) or rec.get("status") not in ("done", "skipped"):
        return False
    pts = rec.get("points")
    if not isinstance(pts, dict) or not set(pts) <= set(KEYS):
        return False
    if rec["status"] == "done" and set(pts) != set(KEYS):
        return False
    return all(isinstance(p, list) and len(p) == 2 and
               all(type(v) in (int, float) and 0 <= v <= size for v in p) for p in pts.values())


class Store:
    def __init__(self, path: Path, ids, cache: Path, proposals=None):
        self.path, self.ids, self.cache, self.lock = path, ids, cache, threading.Lock()
        self.proposals = proposals or {}
        self.marks = json.loads(path.read_text()) if path.exists() else {}

    def save(self, image_id, rec):
        with self.lock:
            self.marks[image_id] = {"status": rec["status"], "points": rec["points"]}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.marks, indent=1))
            tmp.replace(self.path)


def make_server(store: Store, port: int):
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
            if self.path == "/api/state":
                return self.reply(200, {"bones": BONES, "ids": store.ids, "marks": store.marks,
                                        "proposals": store.proposals,
                                        "guide": {"id": GUIDE_ID, "points": GUIDE_POINTS}})
            m = re.fullmatch(r"/image/(\w+)", self.path)
            if m and (m[1] in store.ids or m[1] == GUIDE_ID):
                return self.reply(200, (store.cache / f"{m[1]}.png").read_bytes(), "image/png")
            self.reply(404, {"error": "not found"})

        def do_POST(self):
            m = re.fullmatch(r"/api/mark/(\w+)", self.path)
            # Requiring JSON stops other websites from posting to this local server.
            if not m or m[1] not in store.ids or self.headers.get("Content-Type") != "application/json":
                return self.reply(404, {"error": "not found"})
            try:
                rec = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 20000)))
            except (ValueError, TypeError):
                return self.reply(400, {"error": "bad JSON"})
            if not valid(rec):
                return self.reply(400, {"error": "invalid marks"})
            store.save(m[1], rec)
            self.reply(200, {"ok": True})

        def log_message(self, *a):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), H)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("runs/v2s_640/train.csv"))
    p.add_argument("--cache", type=Path, default=Path("data/cache/640"))
    p.add_argument("--out", type=Path, default=Path("annotations/keypoints.json"))
    p.add_argument("--proposals", type=Path, help="JSON of model-predicted points to correct")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    ids = choose(pd.read_csv(a.train, dtype={"id": str}), a.n)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    props = json.loads(a.proposals.read_text()) if a.proposals else None
    print(f"open http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    make_server(Store(a.out, ids, a.cache, props), a.port).serve_forever()


if __name__ == "__main__":
    main()
