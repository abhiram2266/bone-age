"""Turn raw X-rays into small, contrast-normalised, square PNGs.

    python -m boneage.preprocess --images data/raw/<folder> --out data/cache/640
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def normalise(img: np.ndarray, size: int = 640) -> np.ndarray:
    """Greyscale image -> contrast-normalised uint8 square.

    Aspect ratio is kept (padding, not stretching) because later phases
    measure bone widths.
    """
    if img.ndim != 2 or min(img.shape) < 32:
        raise ValueError(f"expected a greyscale image of at least 32px, got {img.shape}")
    lo, hi = np.percentile(img, (1, 99))
    if hi - lo < 1:
        raise ValueError("image has no contrast")
    img = (np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)

    # Polarity is left alone on purpose. No RSNA film is stored inverted, and
    # guessing from the border wrongly flipped about 1% that have white frames.
    h, w = img.shape
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    out = np.zeros((size, size), np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y + nh, x:x + nw] = img
    return out


def read_grey(path) -> np.ndarray:
    # imdecode handles non-ASCII Windows paths, which cv2.imread does not.
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def _one(src: Path, out: Path, size: int):
    dst = out / f"{src.stem}.png"
    if dst.exists():
        return None
    try:
        ok, buf = cv2.imencode(".png", normalise(read_grey(src), size))
        tmp = dst.with_suffix(".tmp")
        buf.tofile(str(tmp))
        tmp.replace(dst)  # an interrupted run never leaves a half-written PNG
    except Exception as e:
        return f"{src.name}: {e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/cache/640"))
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    files = sorted(a.images.glob("*.png"))
    if not files:
        raise SystemExit(f"no PNG files in {a.images}")
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(a.workers) as ex:
        errors = [e for e in ex.map(lambda f: _one(f, a.out, a.size), files) if e]
    print(f"{len(files) - len(errors)} of {len(files)} images ready in {a.out}")
    for e in errors:
        print("FAILED", e)


if __name__ == "__main__":
    main()
