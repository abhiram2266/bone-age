"""Train the whole-hand baseline.

    python -m boneage.train --csv data/raw/boneage-training-dataset.csv
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from .cooling import Cooler
from .data import HandDataset, load_labels, load_official_val, split
from .model import AGE_STD, BACKBONES, WholeHandNet


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    err, sex = [], []
    for x, male, age in loader:
        with torch.autocast(device, enabled=device == "cuda"):
            x, male_d = x.to(device), male.to(device)
            # Average the image and its mirror image.
            pred = (model(x, male_d) + model(x.flip(-1), male_d)) / 2
        err.append((pred.float().cpu() - age).abs())
        sex.append(male[:, 0])
    err, sex = torch.cat(err), torch.cat(sex)
    if not torch.isfinite(err).all():
        raise RuntimeError("model produced non-finite predictions")
    out = {"mae": err.mean().item()}
    for name, v in (("female", 0), ("male", 1)):
        if (sex == v).any():
            out[f"mae_{name}"] = err[sex == v].mean().item()
    return out


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    ckpt = a.out / "last.pt"
    if ckpt.exists() and not a.resume:
        raise SystemExit(f"{ckpt} exists: pass --resume to continue it, or choose another --out")

    parts = split(load_labels(a.csv), a.seed)
    if a.extra:
        more = load_official_val(a.extra, a.extra_cache)
        if set(more["id"]) & set(pd.concat(parts)["id"]):
            raise SystemExit("extra films share ids with the main set")
        parts = (pd.concat([parts[0], more], ignore_index=True), *parts[1:])  # validation and test never change
    for name, d in zip(("train", "val", "test"), parts):
        d.to_csv(a.out / f"{name}.csv", index=False)
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=device == "cuda",
              persistent_workers=a.workers > 0)
    tr = DataLoader(HandDataset(parts[0], a.cache, True), shuffle=True, drop_last=len(parts[0]) > a.batch, **kw)
    va = DataLoader(HandDataset(parts[1], a.cache), **kw)

    model = WholeHandNet(not a.no_pretrained, a.backbone).to(device)
    if a.init and not ckpt.exists():
        s = torch.load(a.init, map_location=device, weights_only=True)
        if s["backbone"] != a.backbone:
            raise SystemExit(f"{a.init} holds {s['backbone']}, not {a.backbone}")
        done = pd.read_csv(a.init.parent / "train.csv", dtype={"id": str})["id"]
        if set(done) & set(pd.concat(parts[1:])["id"].astype(str)):
            raise SystemExit("the starting weights were trained on films used here for validation or test")
        model.load_state_dict(s["model"])
    # A running average of the weights is usually more accurate than the last step.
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
        for i, (x, male, age) in enumerate(tr):
            with torch.autocast(device, enabled=device == "cuda"):
                pred = model(x.to(device), male.to(device))
            loss = (pred.float() - age.to(device)).abs().mean()
            # The last group of an epoch can be smaller than --accum.
            group = min(a.accum, len(tr) - i // a.accum * a.accum)
            scaler.scale(loss / AGE_STD / group).backward()
            if (i + 1) % a.accum == 0 or i + 1 == len(tr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                ema.update_parameters(model)
                opt.zero_grad(set_to_none=True)
                sched.step()
            total += loss.item()
            cooler()
            if (i + 1) % 250 == 0:
                print(f"epoch {epoch} batch {i + 1}/{len(tr)} train MAE {total / (i + 1):.1f} "
                      f"({(i + 1) * a.batch / (time.time() - t0):.0f} img/s)", flush=True)
        m = {"epoch": epoch, "train_mae": total / len(tr), **evaluate(ema, va, device)}
        print(cooler.report(), flush=True)
        print(json.dumps({k: round(v, 2) for k, v in m.items()}), flush=True)
        with open(a.out / "log.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        if m["mae"] < best:
            best = m["mae"]
            torch.save({"model": ema.module.state_dict(), "backbone": a.backbone, "val_mae": best}, a.out / "best.pt")
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "backbone": a.backbone, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "epochs": a.epochs, "best": best}, tmp)
        tmp.replace(ckpt)
    print(f"best validation MAE: {best:.2f} months")
    return best


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=Path("data/cache/640"))
    p.add_argument("--out", type=Path, default=Path("runs/baseline"))
    p.add_argument("--extra", type=Path, help="label file of RSNA's official validation set, added to training only")
    p.add_argument("--extra-cache", type=Path, default=Path("data/cache/official_val"))
    p.add_argument("--backbone", choices=sorted(BACKBONES), default="efficientnet_v2_s")
    p.add_argument("--init", type=Path, help="start from this best.pt, for example one trained on smaller pictures")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--ema", type=float, default=0.998)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=4, help="batches per optimiser step")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
