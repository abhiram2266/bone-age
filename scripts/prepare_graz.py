"""Clean front-view wrist films of GRAZPEDWRI-DX (CC BY 4.0) -> data/cache/graz and data/external/graz.csv.

Used only as extra training films for the boy-or-girl network. Films with a cast or metal are left out.
"""
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from boneage.preprocess import normalise  # noqa: E402

RAW, OUT = ROOT / "data/raw/graz", ROOT / "data/cache/graz"


def part(job):
    archive, names = job
    bad = []
    with zipfile.ZipFile(archive) as z:
        for n in names:
            dst = OUT / f"{n}.png"
            if dst.exists():
                continue
            try:
                img = cv2.imdecode(np.frombuffer(z.read(f"{n}.png"), np.uint8), cv2.IMREAD_UNCHANGED)  # 16 bit
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                buf = cv2.imencode(".png", normalise(img))[1]
                tmp = dst.with_suffix(".tmp")
                buf.tofile(str(tmp))
                tmp.replace(dst)
            except Exception as e:
                bad.append(f"{n}: {e}")
    return bad


if __name__ == "__main__":
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RAW / "dataset.csv")
    d = d[(d["projection"] == 1) & d["cast"].isna() & d["metal"].isna() & d["gender"].isin(["M", "F"]) & d["age"].notna()]
    where = {Path(n).stem: a for a in sorted(RAW.glob("images_part*.zip")) for n in zipfile.ZipFile(a).namelist()}
    lost = [n for n in d["filestem"] if n not in where]
    jobs = [(a, [n for n in d["filestem"] if where.get(n) == a]) for a in sorted(set(where.values()))]
    with ThreadPoolExecutor(2) as ex:
        bad = [b for r in ex.map(part, jobs) for b in r]
    d = d[[(OUT / f"{n}.png").exists() for n in d["filestem"]]]
    out = pd.DataFrame({"id": d["filestem"], "patient": d["patient_id"], "age": d["age"] * 12,  # real age, not bone age
                        "male": (d["gender"] == "M").astype(int), "cache": "data/cache/graz"})
    out.to_csv(ROOT / "data/external/graz.csv", index=False)
    print(len(out), "films,", out["patient"].nunique(), "children, boys", round(out["male"].mean(), 3),
          "| not in the archives:", len(lost), "| failed:", bad[:5], len(bad))
