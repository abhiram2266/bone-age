"""Do the per-bone explanations hold up? Measured on validation X-rays only.

    python -m boneage.check_explanations runs/perbone_v2s
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .bones import KEYS
from .evaluate import summary
from .perbone import CropDataset, PerBoneNet, predict


def without(p, hide):
    """Final age when the bones in `hide` (bool, hands x bones) get no vote; others are re-weighted."""
    w = p["weights"] * ~hide
    total = w.sum(1)
    ok = total > 1e-6
    return np.where(ok, (w * p["ages"]).sum(1) / np.where(ok, total, 1), np.nan)


def removal_test(p, k, seed=0):
    """Remove k bones by weight (highest, lowest, random): mean shift of the result, and the new error."""
    r = np.random.default_rng(seed)
    use = p["keep"].sum(1) == len(KEYS)
    q = {n: v[use] for n, v in p.items()}
    order = {"highest weight": np.argsort(-q["weights"], 1), "lowest weight": np.argsort(q["weights"], 1),
             "random": np.argsort(r.random(q["weights"].shape), 1)}
    out = {}
    for name, o in order.items():
        hide = np.zeros(q["weights"].shape, bool)
        np.put_along_axis(hide, o[:, :k], True, 1)
        f = without(q, hide)
        out[name] = {"shift": float(np.abs(f - q["final"]).mean()), "error": float(np.abs(f - q["target"]).mean())}
    return out


def interval_test(p, level=0.9, seed=0):
    """Set the uncertainty range on one half of the hands and test its coverage on the other half."""
    err = np.abs(p["final"] - p["target"])
    # Uncertainty of the result: the bones' own expected errors, plus how much the bones disagree.
    own = (p["weights"] * p["spread"]).sum(1)
    disagree = np.sqrt((p["weights"] * (p["ages"] - p["final"][:, None]) ** 2).sum(1))
    scale = own + disagree
    idx = np.random.default_rng(seed).permutation(len(err))
    a, b = idx[:len(idx) // 2], idx[len(idx) // 2:]
    n = len(a)
    q = np.quantile(err[a] / scale[a], min(1, np.ceil((n + 1) * level) / n), method="higher")
    cut = np.quantile(scale[b], (1 / 3, 2 / 3))
    third = np.digitize(scale[b], cut)
    return {"factor": float(q), "coverage": float((err[b] <= q * scale[b]).mean()),
            "mean_half_width": float((q * scale[b]).mean()),
            "error_when_confident": float(err[b][third == 0].mean()),
            "error_when_unsure": float(err[b][third == 2].mean())}


def interval(p, level=0.9, splits=200):
    """The range the app uses: width set on all hands, coverage measured on halves not used to set it."""
    runs = [interval_test(p, level, i) for i in range(splits)]
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
    err = np.abs(p["final"] - p["target"])
    disagree = np.sqrt((p["weights"] * (p["ages"] - p["final"][:, None]) ** 2).sum(1))
    scale = (p["weights"] * p["spread"]).sum(1) + disagree
    n = len(err)
    out["factor"] = float(np.quantile(err / scale, min(1, np.ceil((n + 1) * level) / n), method="higher"))
    out["mean_half_width"] = float((out["factor"] * scale).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--crops", type=Path, default=Path("data/crops"))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    df = pd.read_csv(a.run / "val.csv", dtype={"id": str})
    if set(df["id"]) & set(pd.read_csv(a.run / "train.csv", dtype={"id": str})["id"]):
        raise SystemExit("validation images overlap the training images")
    s = torch.load(a.run / "best.pt", map_location="cpu", weights_only=True)
    m = PerBoneNet(False, s["backbone"])
    m.load_state_dict(s["model"])
    p = predict(m.to(a.device), DataLoader(CropDataset(df, a.crops), a.batch), a.device)
    gap = np.abs((p["weights"] * p["ages"]).sum(1) - p["final"]).max()
    bones = {k: {"error": float(np.abs(p["ages"][:, n] - p["target"])[p["keep"][:, n]].mean()),
                 "mean_weight": float(p["weights"][:, n].mean())} for n, k in enumerate(KEYS)}
    res = {"final": summary(p["final"], df), "sum_check_max_gap": float(gap), "bones": bones,
           "removal": {k: removal_test(p, k) for k in (1, 3, 6)}, "interval": interval(p)}
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 3)))
    (a.run / "explanations.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
