"""Cut the 13 bone regions out of the ORIGINAL films, upright and at a common scale.

    python -m boneage.crops --landmarks data/landmarks.json --images data/raw/rsna/... --out data/crops
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from .bones import KEYS
from .preprocess import read_grey

PX = 160
# bone: (from, to) gives the direction towards the fingertip; side = crop width / hand length
AXIS = {"radius": ("wrist", "mc3"), "ulna": ("wrist", "mc3"), "mc1": ("mc1", "pp1"), "mc3": ("mc3", "mp3"),
        "mc5": ("mc5", "mp5"), "pp1": ("mc1", "dp1"), "pp3": ("mc3", "mp3"), "pp5": ("mc5", "mp5"),
        "mp3": ("pp3", "dp3"), "mp5": ("pp5", "dp5"), "dp1": ("pp1", "dp1"), "dp3": ("mp3", "dp3"),
        "dp5": ("mp5", "dp5")}
SIDE = {"radius": .32, "ulna": .26, "mc1": .22, "mc3": .20, "mc5": .19, "pp1": .20, "pp3": .20, "pp5": .18,
        "mp3": .18, "mp5": .16, "dp1": .18, "dp3": .16, "dp5": .15}


def to_raw(points, shape, size=640):
    """640px square coordinates -> coordinates in the original film (inverse of preprocess.normalise)."""
    h, w = shape
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    off = np.array([(size - nw) // 2, (size - nh) // 2])
    return (np.asarray(points, float) + 0.5 - off) * [w / nw, h / nh] - 0.5


def transforms(points, px=PX):
    """One 2x3 matrix per bone, mapping film coordinates to crop coordinates.

    In every crop the fingertip direction is up and the thumb side is right,
    so left hands, right hands and rotated films all look alike.
    """
    p = dict(zip(KEYS, np.asarray(points, float)))
    p["wrist"] = (p["radius"] + p["ulna"]) / 2
    length = np.linalg.norm(p["mc3"] - p["wrist"]) + np.linalg.norm(p["mp3"] - p["mc3"])
    up, side = p["mc3"] - p["wrist"], p["radius"] - p["ulna"]
    right = np.sign(side[0] * -up[1] + side[1] * up[0]) or 1.0
    out = []
    for k in KEYS:
        a, b = AXIS[k]
        u = p[b] - p[a]
        u = u / max(np.linalg.norm(u), 1e-6)
        r = np.array([-u[1], u[0]]) * right
        m = np.stack([r, -u]) * px / (SIDE[k] * length)
        out.append(np.hstack([m, ((px - 1) / 2 - m @ p[k])[:, None]]))
    return out


def cut(film, points640, px=PX):
    """-> uint8 array (13, px, px)"""
    out = []
    for m in transforms(to_raw(points640, film.shape), px):
        scale = np.sqrt(abs(np.linalg.det(m[:, :2])))
        src = film
        if scale < 0.6:  # blur first when shrinking, to avoid false texture
            x0, y0, x1, y1 = _bounds(m, px, film.shape)
            src = film.copy()
            if x1 > x0 and y1 > y0:
                src[y0:y1, x0:x1] = cv2.GaussianBlur(film[y0:y1, x0:x1], (0, 0), 0.45 / scale)
        out.append(cv2.warpAffine(src, m, (px, px), flags=cv2.INTER_LINEAR))
    return np.stack(out)


def _bounds(m, px, shape):
    c = np.array([[0, 0], [px, 0], [0, px], [px, px]], float)
    q = (c - m[:, 2]) @ np.linalg.inv(m[:, :2]).T
    lo, hi = np.floor(q.min(0)).astype(int) - 8, np.ceil(q.max(0)).astype(int) + 8
    return max(lo[0], 0), max(lo[1], 0), min(hi[0], shape[1]), min(hi[1], shape[0])


def _one(item, images, out):
    i, pts = item
    dst = out / f"{i}.png"
    if not dst.exists():
        strip = np.hstack(cut(read_grey(images / f"{i}.png"), pts))
        tmp = dst.with_suffix(".tmp")
        cv2.imencode(".png", strip)[1].tofile(str(tmp))
        tmp.replace(dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--landmarks", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/crops"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    marks = json.loads(a.landmarks.read_text())
    # Bones the finder is not sure about are listed as missing: they get no vote on the age.
    missing = {i: [k for k in KEYS if r["confidence"][k] < 0.8] for i, r in marks.items()}
    (a.out / "missing.json").write_text(json.dumps({i: m for i, m in missing.items() if m}, indent=0))
    items = [(i, [r["points"][k] for k in KEYS]) for i, r in marks.items()]
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(partial(_one, images=a.images, out=a.out), items, chunksize=32))
    print(len(items), "hands cropped")


if __name__ == "__main__":
    main()
