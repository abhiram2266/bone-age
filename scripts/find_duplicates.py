"""Find films that are copies of each other across all sets. Writes data/duplicates.csv."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from boneage.preprocess import read_grey

SETS = {"rsna": "data/cache/640", "official_val": "data/cache/official_val", "official_test": "data/cache/official_test"}


def small(f):
    x = cv2.resize(read_grey(f), (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    x -= x.mean()
    return x / np.linalg.norm(x)


if __name__ == "__main__":
    files = [(s, f) for s, d in SETS.items() for f in sorted(Path(d).glob("*.png"))]
    with ThreadPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(lambda t: small(t[1]), files)))
    rows, top = [], []
    for i in range(0, len(X), 1000):
        s = X[i:i + 1000] @ X.T
        for a, b in zip(*np.where(s > 0.97)):
            if i + a < b:
                rows.append((*files[i + a], *files[b], s[a, b]))
        s[np.arange(len(s)), np.arange(i, i + len(s))] = -1
        top.append(s.max(1))
    top = np.concatenate(top)
    print("films", len(X), "| nearest-other similarity percentiles", np.percentile(top, (50, 90, 99, 99.9)).round(3))
    d = pd.DataFrame(rows, columns=["set_a", "a", "set_b", "b", "similarity"])
    for c in "ab":
        d[c] = d[c].map(lambda p: p.stem)
    d.sort_values("similarity", ascending=False).to_csv("data/duplicates.csv", index=False)
    print(len(d), "pairs above 0.97;", (d.similarity > .99).sum(), "above 0.99;", (d.similarity > .999).sum(), "above 0.999")
    print(d.sort_values("similarity", ascending=False).head(25).to_string())
