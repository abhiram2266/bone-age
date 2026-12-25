"""Resumable parallel download of the RSNA bone age archive from Kaggle.

    python scripts/download_rsna.py          (run again to resume)
"""
import json
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/kmader/rsna-bone-age"
OUT = Path(__file__).resolve().parents[1] / "data/raw/archive/rsna-bone-age.zip"
CHUNK, WORKERS = 32 << 20, 8


def open_range(a, b):
    req = urllib.request.Request(URL, headers={"Range": f"bytes={a}-{b}", "User-Agent": "python-urllib"})
    r = urllib.request.urlopen(req, timeout=60)
    if r.status != 206:
        r.close()
        raise RuntimeError(f"server ignored the range request (status {r.status})")
    return r


def main():
    with open_range(0, 0) as r:
        size = int(r.headers["Content-Range"].rsplit("/", 1)[1])
    part, state = OUT.with_suffix(".part"), OUT.with_suffix(".json")
    if OUT.exists() and OUT.stat().st_size == size:
        print("already complete", flush=True)
        return
    done = set()
    if part.exists() and state.exists():
        s = json.loads(state.read_text())
        if s["size"] == size and s["chunk"] == CHUNK:
            done = set(s["done"])
    if not part.exists() or part.stat().st_size != size:
        done = set()
        with open(part, "wb") as f:
            f.truncate(size)
    lock, t0, got = threading.Lock(), time.time(), [0]

    def fetch(i):
        a, b = i * CHUNK, min((i + 1) * CHUNK, size) - 1
        for attempt in range(8):
            try:
                with open_range(a, b) as r, open(part, "r+b") as f:
                    f.seek(a)
                    n = 0
                    while block := r.read(1 << 20):
                        f.write(block)
                        n += len(block)
                if n != b - a + 1:
                    raise OSError(f"short read: {n}")
                break
            except Exception as e:
                if attempt == 7:
                    raise
                print(f"chunk {i} retry {attempt + 1}: {e}", flush=True)
                time.sleep(min(60, 2 ** attempt))
        with lock:
            done.add(i)
            got[0] += n
            tmp = state.with_suffix(".tmp")
            tmp.write_text(json.dumps({"size": size, "chunk": CHUNK, "done": sorted(done)}))
            tmp.replace(state)
            if len(done) % 5 == 0 or len(done) == total:
                rate = got[0] / (time.time() - t0)
                print(f"{len(done)}/{total} chunks, {rate / 1e6:.1f} MB/s, "
                      f"~{(total - len(done)) * CHUNK / rate / 60:.0f} min left", flush=True)

    total = -(-size // CHUNK)
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(fetch, [i for i in range(total) if i not in done]))
    part.replace(OUT)
    state.unlink()
    print("DOWNLOAD COMPLETE", OUT, flush=True)


if __name__ == "__main__":
    main()
