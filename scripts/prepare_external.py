"""Prepare the two outside test sets (images only, no scoring): six-expert RSNA test and the Digital Hand Atlas."""
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boneage.preprocess import normalise

OUT = Path("data/external")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_excel("data/raw/official/test_raw.xlsx")
    t = pd.DataFrame({"id": t["Case ID"].astype(str), "age": t["Ground truth bone age (months)"].astype(float),
                      "male": (t["Sex"].str.strip() == "M").astype(int)})
    assert len(t) == 200 and t.notna().all().all() and set(t["male"]) == {0, 1}
    t.to_csv(OUT / "experts6.csv", index=False)

    d = pd.read_csv("data/raw/dha_labels.csv", dtype={"id": str})
    d = d[(d["reading1"] > 0) & (d["reading2"] > 0)].reset_index(drop=True)
    d["age"] = (d["reading1"] + d["reading2"]) * 6  # average of both experts, in months
    raw, cache = Path("data/raw/dha_films"), Path("data/cache/dha")
    raw.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    archive = "data/raw/dha_archive/dha.zip"
    with zipfile.ZipFile(archive) as z:
        jpg = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".jpg")}

    def work(ids):
        with zipfile.ZipFile(archive) as z:
            for i in ids:
                if (cache / f"{i}.png").exists():
                    continue
                film = cv2.imdecode(np.frombuffer(z.read(jpg[i]), np.uint8), cv2.IMREAD_GRAYSCALE)
                cv2.imencode(".png", film)[1].tofile(str(raw / f"{i}.png"))
                cv2.imencode(".png", normalise(film))[1].tofile(str(cache / f"{i}.png"))

    ids = list(d["id"])
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, [ids[k::16] for k in range(16)]))
    d[["id", "age", "male", "reading1", "reading2", "race", "real_age"]].to_csv(OUT / "atlas.csv", index=False)
    print("experts6", len(t), "| atlas", len(d), "films ready", len(list(cache.glob("*.png"))))


if __name__ == "__main__":
    main()
