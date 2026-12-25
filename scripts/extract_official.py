"""Unpack RSNA's official validation (1,425) and competition test (200) sets, and write clean label files."""
import io
import zipfile
from pathlib import Path, PurePosixPath as P

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data/raw"
A, OUT = ROOT / "official_archive", ROOT / "official"


def images(z, dst):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for i in z.infolist():
        name = P(i.filename).name  # folders inside the archive are ignored, so nothing lands elsewhere
        if i.is_dir() or not name.lower().endswith(".png") or name.startswith("._"):
            continue
        (dst / name).write_bytes(z.read(i))  # a checksum mismatch raises
        n += 1
    return n


if __name__ == "__main__":
    with zipfile.ZipFile(A / "val.zip") as z:
        for i in z.infolist():
            if i.filename.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(i))) as inner:
                    print(i.filename, images(inner, OUT / "val"), "images")
            elif i.filename.endswith(".csv"):
                (OUT / "val_raw.csv").write_bytes(z.read(i))
    with zipfile.ZipFile(A / "test.zip") as z:
        print("test", images(z, OUT / "test"), "images")
        x = next(i for i in z.infolist() if i.filename.endswith(".xlsx"))
        (OUT / "test_raw.xlsx").write_bytes(z.read(x))
    print(pd.read_csv(OUT / "val_raw.csv").head(3))
