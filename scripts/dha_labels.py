"""Read the Digital Hand Atlas labels out of the DICOM headers, straight from the zip.

Study Description (0008,1030) holds: real age, Tanner stage, height cm, weight kg, trunk height cm, reading 1, reading 2
(ages in years; same order as the table on the atlas website). No names or birth dates are read.
"""
import struct
import zipfile
from pathlib import Path, PurePosixPath as P

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ["real_age", "tanner", "height", "weight", "trunk", "reading1", "reading2"]


def study_description(b):
    i = b.find(b"\x08\x00\x30\x10", 132)
    if i < 0:
        return None
    vr = b[i + 4:i + 6]
    n = struct.unpack("<H", b[i + 6:i + 8])[0] if vr == b"LO" else struct.unpack("<I", b[i + 4:i + 8])[0]
    return b[i + 8:i + 8 + n].decode("latin1").strip(" \0") if n < 200 else None


if __name__ == "__main__":
    rows, bad = [], []
    with zipfile.ZipFile(ROOT / "data/raw/dha_archive/dha.zip") as z:
        for name in z.namelist():
            if not name.lower().endswith(".dcm"):
                continue
            with z.open(name) as f:
                text = study_description(f.read(8000))
            try:
                v = [float(x) if x.strip() else None for x in text.split(",")]
                assert len(v) == len(COLS)
            except (AttributeError, ValueError, AssertionError):
                bad.append((name, text))
                continue
            group, folder = P(name).parts[2:4]
            rows.append({"id": P(name).stem, "file": name, "race": group[:3], "male": int(group[3] == "M"),
                         "folder_age": int(folder[4:]), **dict(zip(COLS, v))})
    d = pd.DataFrame(rows)
    d.to_csv(ROOT / "data/raw/dha_labels.csv", index=False)
    print(len(d), "labelled,", len(bad), "unreadable", bad[:5])
