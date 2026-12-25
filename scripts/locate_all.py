"""Run the bone finder on every prepared X-ray (several processes, CPU only).

    python scripts/locate_all.py runs/landmarks_r2/best.pt data/landmarks.json [folder of prepared films]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boneage.bones import KEYS
from boneage.landmarks import LandmarkNet, predict, predict_any_rotation
from boneage.preprocess import read_grey

CACHE = Path(sys.argv[3] if len(sys.argv) > 3 else "data/cache/640")
WORKERS = 4


def work(args):
    model_path, ids = args
    torch.set_num_threads(3)
    m = LandmarkNet(False)
    m.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    out = {}
    for k in range(0, len(ids), 8):
        part = ids[k:k + 8]
        xy, conf = predict(m, [read_grey(CACHE / f"{i}.png") for i in part])
        for i, q, c in zip(part, xy, conf):
            if c.min() < 0.95:
                q, c = predict_any_rotation(m, read_grey(CACHE / f"{i}.png"))
            out[i] = {"points": {n: [round(float(v), 1) for v in t] for n, t in zip(KEYS, q)},
                      "confidence": {n: round(float(v), 3) for n, v in zip(KEYS, c)}}
    return out


if __name__ == "__main__":
    ids = sorted(p.stem for p in CACHE.glob("*.png"))
    res = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for r in ex.map(work, [(sys.argv[1], ids[k:k + 400]) for k in range(0, len(ids), 400)]):
            res.update(r)
            print(len(res), "/", len(ids), flush=True)
    Path(sys.argv[2]).write_text(json.dumps(res))
    print("LOCATED ALL", flush=True)
