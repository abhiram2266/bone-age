"""Score trained networks, and their average, on images they never trained on.

    python -m boneage.evaluate runs/v2s_640 runs/convnext_640
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import HandDataset
from .model import WholeHandNet


@torch.no_grad()
def predict(run: Path, df, cache, device, batch=8):
    s = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model = WholeHandNet(False, s["backbone"])
    model.load_state_dict(s["model"])
    model.to(device).eval()
    out = []
    for x, male, _ in DataLoader(HandDataset(df, cache), batch):
        x, male = x.to(device), male.to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            p = (model(x, male) + model(x.flip(-1), male)) / 2
        out.append(p.float().cpu())
    return torch.cat(out).numpy()


def summary(pred, df, seed=0):
    err = np.abs(pred - df["age"].to_numpy())
    boot = np.random.default_rng(seed).choice(err, (2000, len(err))).mean(1)
    male = df["male"].to_numpy() == 1
    return {"MAE": err.mean(), "low95": np.quantile(boot, .025), "high95": np.quantile(boot, .975),
            "girls": err[~male].mean(), "boys": err[male].mean(), "within_12m_%": 100 * (err <= 12).mean(),
            "worst": err.max()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--cache", type=Path, default=Path("data/cache/640"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--final-test", action="store_true", help="use the held-out test images: once, at the very end")
    a = p.parse_args()
    part = "test.csv" if a.final_test else "val.csv"
    dfs = [pd.read_csv(r / part, dtype={"id": str}) for r in a.runs]
    if any(not d["id"].equals(dfs[0]["id"]) for d in dfs):
        raise SystemExit("these runs used different splits, so they cannot be compared")
    # Refuse if any scored image was used for training by any of the networks.
    for r in a.runs:
        if set(pd.read_csv(r / "train.csv", dtype={"id": str})["id"]) & set(dfs[0]["id"]):
            raise SystemExit(f"{r}: scored images overlap its training images")
    preds = {r.name: predict(r, dfs[0], a.cache, a.device) for r in a.runs}
    rows = {}
    for k in range(1, len(preds) + 1):
        for c in combinations(preds, k):
            rows[" + ".join(c)] = summary(np.mean([preds[n] for n in c], 0), dfs[0])
    print(f"{part}: {len(dfs[0])} images, errors in months")
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == "__main__":
    main()
