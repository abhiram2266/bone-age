"""Boy or girl from the hand X-ray alone.

    python -m boneage.sex --csv data/raw/rsna/boneage-training-dataset.csv --out runs/sex

The share of boys in the data swings with age (39% to 77%), so a network could score well by reading the age and
naming the more common sex. Every film is therefore weighted so that boys and girls count equally at each age, in
training and in scoring. With these weights any guess based on age alone scores 50%.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from torchvision import models

from .cooling import Cooler
from .data import HandDataset, load_labels, load_official_val, split
from .model import BACKBONES

BANDS = [0, 60, 96, 120, 144, 168, 300]  # months, for the report


class SexNet(nn.Module):
    def __init__(self, pretrained=True, backbone="convnext_tiny"):
        super().__init__()
        dim = BACKBONES[backbone]
        self.features = models.get_model(backbone, weights="DEFAULT" if pretrained else None).features
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, 1))

    def forward(self, x):
        """-> log-odds of male"""
        return self.head(self.features(x.expand(-1, 3, -1, -1)).mean((-1, -2))).squeeze(1)


class WeightTable:
    """Weight that makes both sexes count equally in every year of bone age. Set on training films only."""

    def __init__(self, age, male):
        year, male = self._year(age), np.asarray(male).astype(int)
        n = np.zeros((20, 2))
        np.add.at(n, (year, male), 1)
        # At least 10 films per cell are assumed, so one rare film cannot get an extreme weight.
        self.w = n.sum(1, keepdims=True) / 2 / np.maximum(n, 10)

    @staticmethod
    def _year(age):
        return np.clip(np.asarray(age) // 12, 0, 19).astype(int)

    def __call__(self, age, male):
        return self.w[self._year(age), np.asarray(male).astype(int)]


def fair_weights(df):
    """One weight per film. Each source is balanced alone, because the share of boys differs between sources."""
    w = pd.Series(1.0, index=df.index)
    for _, d in df.groupby(df["source"]):
        w[d.index] = WeightTable(d["age"], d["male"])(d["age"], d["male"])
    return w


class SexDataset(HandDataset):
    """Training films: gives each film's weight in place of its age."""

    def __getitem__(self, i):
        x, male, _ = super().__getitem__(i)
        return x, male, torch.tensor(float(self.df["weight"].iloc[i]))


def report(p, male, age):
    """p: chance of male. Accuracy is the mean of the boys' and girls' accuracy, so guessing gives 0.5."""
    p, male, age = (np.asarray(v, float) for v in (p, male, age))
    if not np.isfinite(p).all():
        raise RuntimeError("model produced non-finite predictions")
    ok, year = (p > 0.5) == (male == 1), WeightTable._year(age)
    w = WeightTable(age, male)(age, male)
    q = np.where(male == 1, p, 1 - p).clip(1e-6, 1)

    def fair(m):
        # Averaged over both sexes inside each age group.
        s = [np.average(ok[m & (male == v)], weights=w[m & (male == v)]) for v in (0, 1) if (m & (male == v)).any()]
        return float(np.mean(s))
    every = np.ones(len(p), bool)
    out = {"loss": float(np.average(-np.log(q), weights=w)), "accuracy": fair(every),
           "girls": float(ok[male == 0].mean()) if (male == 0).any() else None,
           "boys": float(ok[male == 1].mean()) if (male == 1).any() else None, "unweighted": float(ok.mean())}
    out["by_age"] = {f"{a}-{b}": {"n": int(m.sum()), "accuracy": fair(m)} for a, b in zip(BANDS, BANDS[1:])
                     if (m := (age > a) & (age <= b)).any()}
    return out


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    p, male, age = [], [], []
    for x, m, a in loader:
        x = x.to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            z = (model(x) + model(x.flip(-1))) / 2
        p.append(z.float().sigmoid().cpu())
        male.append(m[:, 0])
        age.append(a)
    return tuple(torch.cat(v).numpy() for v in (p, male, age))


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt = a.out / "last.pt"
    if ckpt.exists() and not a.resume:
        raise SystemExit(f"{ckpt} exists: pass --resume to continue it, or choose another --out")
    parts = split(load_labels(a.csv), 0)  # always the same split as the bone age networks
    if a.extra:
        more = load_official_val(a.extra, a.extra_cache)
        if set(more["id"]) & set(pd.concat(parts)["id"]):
            raise SystemExit("extra films share ids with the main set")
        parts = (pd.concat([parts[0], more], ignore_index=True), *parts[1:])
    parts[0]["source"] = "hands"
    if a.wrists:
        more = pd.read_csv(a.wrists, dtype={"id": str}).drop(columns="patient").assign(source="wrists")
        parts = (pd.concat([parts[0], more], ignore_index=True), *parts[1:])
    parts[0]["weight"] = fair_weights(parts[0])
    for name, d in zip(("train", "val", "test"), parts):
        d.to_csv(a.out / f"{name}.csv", index=False)
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    tr = DataLoader(SexDataset(parts[0], a.cache, True), shuffle=True, drop_last=len(parts[0]) > a.batch, **kw)
    va = DataLoader(HandDataset(parts[1], a.cache), **kw)
    model = SexNet(not a.no_pretrained, a.backbone).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=-(-len(tr) // a.accum) * a.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    start, best = 0, float("inf")
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device, weights_only=True)
        for k in ("epochs", "backbone"):
            if s[k] != getattr(a, k):
                raise SystemExit(f"this run was started with --{k} {s[k]}; resume with the same value")
        for obj, k in ((model, "model"), (ema, "ema"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(s[k])
        start, best = s["epoch"] + 1, s["best"]
    cooler = Cooler()
    for epoch in range(start, a.epochs):
        model.train()
        total, t0 = 0.0, time.time()
        for i, (x, male, w) in enumerate(tr):
            with torch.autocast(device, enabled=device == "cuda"):
                z = model(x.to(device))
            loss = (F.binary_cross_entropy_with_logits(z.float(), male[:, 0].to(device), reduction="none") * w.to(device)).mean()
            group = min(a.accum, len(tr) - i // a.accum * a.accum)
            scaler.scale(loss / group).backward()
            if (i + 1) % a.accum == 0 or i + 1 == len(tr):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ema.update_parameters(model)
                opt.zero_grad(set_to_none=True)
                sched.step()
            total += loss.item()
            cooler()
            if (i + 1) % 250 == 0:
                print(f"epoch {epoch} batch {i + 1}/{len(tr)} loss {total / (i + 1):.3f} "
                      f"({(i + 1) * a.batch / (time.time() - t0):.0f} img/s)", flush=True)
        p, male, age = predict(ema, va, device)
        m = {"epoch": epoch, "train_loss": total / len(tr), **report(p, male, age)}
        print(cooler.report(), flush=True)
        print(json.dumps(m), flush=True)
        with open(a.out / "log.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        if m["loss"] < best:
            best = m["loss"]
            torch.save({"model": ema.module.state_dict(), "backbone": a.backbone, "val": {k: m[k] for k in ("loss", "accuracy")}},
                       a.out / "best.pt")
            parts[1].assign(p_male=p).to_csv(a.out / "val_predictions.csv", index=False)
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "backbone": a.backbone, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "epochs": a.epochs,
                    "best": best}, tmp)
        tmp.replace(ckpt)
    return best


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("data/cache/640"))
    p.add_argument("--out", type=Path, default=Path("runs/sex"))
    p.add_argument("--extra", type=Path, help="label file of RSNA's official validation set, added to training only")
    p.add_argument("--extra-cache", type=Path, default=Path("data/cache/official_val"))
    p.add_argument("--wrists", type=Path, help="label file of extra wrist films (scripts/prepare_graz.py), training only")
    p.add_argument("--backbone", choices=sorted(BACKBONES), default="convnext_tiny")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
