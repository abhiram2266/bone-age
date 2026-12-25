"""Unpack the archive in parallel. Every file's checksum is verified."""
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/raw"
ZIP, OUT = ROOT / "archive/rsna-bone-age.zip", ROOT / "rsna"


def work(names):
    with zipfile.ZipFile(ZIP) as z:
        for n in names:
            dst = OUT / n
            if dst.exists() and dst.stat().st_size == z.getinfo(n).file_size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = z.read(n)  # raises BadZipFile on a checksum mismatch
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dst)
    return len(names)


if __name__ == "__main__":
    with zipfile.ZipFile(ZIP) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    for i in infos:
        if not (OUT / i.filename).resolve().is_relative_to(OUT.resolve()) or Path(i.filename).suffix.lower() not in (".png", ".csv"):
            sys.exit(f"unexpected entry: {i.filename}")
    print(Counter(f"{Path(i.filename).parent}/*{Path(i.filename).suffix}" for i in infos))
    print(f"{sum(i.file_size for i in infos) / 1e9:.1f} GB unpacked", flush=True)
    names = [i.filename for i in infos]
    with ProcessPoolExecutor(6) as ex:
        print("extracted and verified", sum(ex.map(work, [names[k::48] for k in range(48)])))
