"""Explainable model: every bone gives its own age, and the result is their weighted average.

    final age = sum over bones of weight * bone age        (exact, by construction)

    python -m boneage.perbone --splits runs/v2s_640 --crops data/crops --out runs/perbone_v2s
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

from .bones import KEYS
from .cooling import Cooler
from .data import load_official_val
from .model import AGE_MEAN, AGE_STD, BACKBONES
from .preprocess import read_grey

N = len(KEYS)


class CropDataset(Dataset):
    def __init__(self, df, crops, augment=False):
        self.df, self.augment = df.reset_index(drop=True), augment
        # Films from another source name their own folder in the "crops" column.
        own = self.df["crops"] if "crops" in self.df else [None] * len(self.df)
        self.files = [Path(c if isinstance(c, str) else crops) / f"{i}.png" for i, c in zip(self.df["id"], own)]
        miss = {}
        for d in {f.parent for f in self.files}:
            miss.update(json.loads((d / "missing.json").read_text()))
        self.keep = {}
        for i in self.df["id"]:
            k = torch.tensor([b not in miss.get(i, []) for b in KEYS])
            self.keep[i] = k if k.any() else torch.ones(N, dtype=torch.bool)
        gone = [f.stem for f in self.files if not f.exists()]
        if gone:
            raise FileNotFoundError(f"{len(gone)} crop files missing, e.g. {gone[:3]}")
        # Small shifts, turns and zooms cover the bone finder's own placement error.
        self.geo = v2.RandomAffine(degrees=12, translate=(0.07, 0.07), scale=(0.88, 1.14),
                                   interpolation=v2.InterpolationMode.BILINEAR)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = read_grey(self.files[i])
        px = x.shape[0]
        x = torch.from_numpy(np.ascontiguousarray(x)).float().view(px, N, px).permute(1, 0, 2)[:, None] / 255
        # Each bone is normalised alone, so exposure differences across the film do not matter.
        x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(0.02)
        if self.augment:
            x = torch.stack([self.geo(c) for c in x])
            x = x * (1 + 0.2 * torch.randn(N, 1, 1, 1)) + 0.15 * torch.randn(N, 1, 1, 1)
            if torch.rand(()) < 0.3:
                x = x + 0.15 * torch.rand(()) * torch.randn_like(x)
        return x, torch.tensor([float(r["male"])]), torch.tensor(float(r["age"])), self.keep[r["id"]]


class PerBoneNet(nn.Module):
    """One shared image network; each bone is read separately and never sees the others."""

    def __init__(self, pretrained=True, backbone="efficientnet_v2_s"):
        super().__init__()
        dim = BACKBONES[backbone]
        self.features = models.get_model(backbone, weights="DEFAULT" if pretrained else None).features
        self.bone = nn.Embedding(N, 64)
        self.sex = nn.Sequential(nn.Linear(1, 32), nn.SiLU())
        self.head = nn.Sequential(nn.LayerNorm(dim + 96), nn.Linear(dim + 96, 256), nn.SiLU(), nn.Dropout(0.2),
                                  nn.Linear(256, 2))

    def train(self, mode=True):
        """Keep batch normalisation on its fixed averages, always.

        Normal batch normalisation mixes all crops of a batch, so while training each bone could read the
        other bones of the same hand. Scoring then lost that signal (8.5 instead of 5.7 months, measured).
        """
        super().train(mode)
        for m in self.features.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x, male, keep=None):
        """x: (B, 13, 1, H, W). keep: optional (B, 13) mask of bones to use."""
        b = x.shape[0]
        f = self.features(x.flatten(0, 1).expand(-1, 3, -1, -1)).mean((-1, -2)).float().view(b, N, -1)
        with torch.autocast(x.device.type, enabled=False):
            e = self.bone.weight[None].expand(b, -1, -1)
            s = self.sex(male.float())[:, None].expand(-1, N, -1)
            z = self.head(torch.cat([f, e, s], -1))
            ages = z[..., 0] * AGE_STD + AGE_MEAN
            log_b = z[..., 1].clamp(-4, 4)  # expected error of this bone, log scale, in units of AGE_STD
            score = -log_b
            if keep is not None:
                score = score.masked_fill(~keep, float("-inf"))
            weights = score.softmax(-1)  # proportional to 1 / expected error
        return (weights * ages).sum(-1), ages, weights, log_b.exp() * AGE_STD


def loss_fn(final, ages, spread, target, keep=None):
    """Final-age error, plus a Laplace likelihood that teaches each bone its age and its own reliability."""
    err = (ages - target[:, None]).abs()
    nll = err / spread + (spread / AGE_STD).log()
    if keep is not None:
        nll = (nll * keep).sum(-1) / keep.sum(-1)
    return (final - target).abs().mean() / AGE_STD * 4 + nll.mean()


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = {k: [] for k in ("final", "ages", "weights", "spread", "target", "male", "keep")}
    for x, male, age, keep in loader:
        x, m = x.to(device), male.to(device)
        with torch.autocast(device, enabled=device == "cuda"):
            r = model(x, m, keep.to(device))
        for k, v in zip(("final", "ages", "weights", "spread"), r):
            out[k].append(v.float().cpu())
        out["target"].append(age)
        out["male"].append(male[:, 0])
        out["keep"].append(keep)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def scores(p):
    e = np.abs(p["final"] - p["target"])
    if not np.isfinite(e).all():
        raise RuntimeError("model produced non-finite predictions")
    return {"mae": float(e.mean()), "mae_female": float(e[p["male"] == 0].mean()),
            "mae_male": float(e[p["male"] == 1].mean()),
            "bones": {k: round(float(np.abs(p["ages"][:, n] - p["target"])[p["keep"][:, n]].mean()), 2)
                      for n, k in enumerate(KEYS)}}


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt = a.out / "last.pt"
    if ckpt.exists() and not a.resume:
        raise SystemExit(f"{ckpt} exists: pass --resume or choose another --out")
    parts = {n: pd.read_csv(a.splits / f"{n}.csv", dtype={"id": str}) for n in ("train", "val", "test")}
    if a.extra:
        more = load_official_val(a.extra, "").drop(columns="cache").assign(crops=str(a.extra_crops))
        if set(more["id"]) & set(pd.concat(parts.values())["id"]):
            raise SystemExit("extra films share ids with the main set")
        parts["train"] = pd.concat([parts["train"], more], ignore_index=True)  # validation and test never change
    for n, d in parts.items():
        d.to_csv(a.out / f"{n}.csv", index=False)
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=device == "cuda", persistent_workers=a.workers > 0)
    tr = DataLoader(CropDataset(parts["train"], a.crops, True), shuffle=True, drop_last=len(parts["train"]) > a.batch, **kw)
    va = DataLoader(CropDataset(parts["val"], a.crops), **kw)
    # This memory layout trains 19% faster here and changes nothing else. (For the 640 px networks it does not help.)
    model = PerBoneNet(not a.no_pretrained, a.backbone).to(device, memory_format=torch.channels_last)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema), use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = -(-len(tr) // a.accum) * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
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
        for i, (x, male, age, found) in enumerate(tr):
            x, male, age, found = x.to(device), male.to(device), age.to(device), found.to(device)
            # Hide some bones at random: no single bone may carry the answer.
            keep = found & (torch.rand(len(x), N, device=device) > a.drop)
            keep = torch.where(keep.any(1, keepdim=True), keep, found)
            with torch.autocast(device, enabled=device == "cuda"):
                final, ages, _, spread = model(x, male, keep)
            loss = loss_fn(final, ages, spread, age, keep)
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
            total += (final.detach() - age).abs().mean().item()
            cooler()
            if (i + 1) % 250 == 0:
                print(f"epoch {epoch} batch {i + 1}/{len(tr)} train MAE {total / (i + 1):.1f} "
                      f"({(i + 1) * a.batch / (time.time() - t0):.0f} hands/s)", flush=True)
        m = {"epoch": epoch, "train_mae": total / len(tr), **scores(predict(ema, va, device))}
        print(cooler.report(), flush=True)
        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
        with open(a.out / "log.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        if m["mae"] < best:
            best = m["mae"]
            torch.save({"model": ema.module.state_dict(), "backbone": a.backbone, "val_mae": best}, a.out / "best.pt")
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "backbone": a.backbone, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "epochs": a.epochs,
                    "best": best}, tmp)
        tmp.replace(ckpt)
    print(f"best validation MAE: {best:.2f} months")
    return best


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", type=Path, default=Path("runs/v2s_640"))
    p.add_argument("--crops", type=Path, default=Path("data/crops"))
    p.add_argument("--out", type=Path, default=Path("runs/perbone_v2s"))
    p.add_argument("--extra", type=Path, help="label file of RSNA's official validation set, added to training only")
    p.add_argument("--extra-crops", type=Path, default=Path("data/crops_official"))
    p.add_argument("--backbone", choices=sorted(BACKBONES), default="efficientnet_v2_s")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--drop", type=float, default=0.25, help="chance of hiding each bone during training")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
