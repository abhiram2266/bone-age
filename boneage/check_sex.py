"""Does the boy-or-girl network look at the hand, or at markers on the film? Measured on validation X-rays.

    python -m boneage.check_sex runs/sex

"hand only": everything outside a wide outline around the hand is blacked out, so letters and markers there are gone.
"no hand":   the opposite. Some signal can remain, because the black shape still shows how big the hand is.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .data import HandDataset
from .sex import SexNet, predict, report

BLACK = -2.0  # grey level 0 after normalisation


def outline(points, size=640, margin=0.4):
    """Bool mask of the hand: hull of the 13 bones, widened by a share of the palm's length."""
    p = np.array(list(points.values()), np.float32)
    palm = np.linalg.norm(np.subtract(points["mc3"], points["radius"]))
    m = np.zeros((size, size), np.uint8)
    hull = np.round(cv2.convexHull(p)).astype(np.int32)
    cv2.fillConvexPoly(m, hull, 1)
    cv2.polylines(m, [hull], True, 1, max(1, int(round(2 * margin * palm))))
    return m.astype(bool)


class Masked(Dataset):
    def __init__(self, df, cache, points, mode):
        self.d, self.points, self.mode = HandDataset(df, cache), points, mode
        self.ids = df["id"].tolist()

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        x, male, age = self.d[i]
        if self.mode != "whole film":
            hand = torch.from_numpy(outline(self.points[self.ids[i]]["points"]))
            x = torch.where((hand if self.mode == "hand only" else ~hand)[None], x, torch.tensor(BLACK))
        return x, male, age


def load(run, device):
    s = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
    m = SexNet(False, s["backbone"])
    m.load_state_dict(s["model"])
    return m.to(device).eval()


def check(run, device, hands=None, cache="data/cache/640", landmarks="data/landmarks.json"):
    points = json.loads(Path(landmarks).read_text())
    df = pd.read_csv(Path(run) / "val.csv", dtype={"id": str})
    df = df[df["id"].isin(points)].reset_index(drop=True)
    if hands:
        df = df.sample(min(hands, len(df)), random_state=0).reset_index(drop=True)
    model, out = load(run, device), {"hands": len(df)}
    for mode in ("whole film", "hand only", "no hand"):
        r = report(*predict(model, DataLoader(Masked(df, cache, points, mode), 8), device))
        out[mode] = {k: r[k] for k in ("accuracy", "girls", "boys", "unweighted")}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--hands", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    out = check(a.run, a.device, a.hands)
    if not a.hands:
        (a.run / "marker_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
