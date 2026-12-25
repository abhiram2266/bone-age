"""Find the 13 growth plates in a prepared 640px X-ray.

    python -m boneage.landmarks train --out runs/landmarks_r1
    python -m boneage.landmarks predict --model runs/landmarks_r1/best.pt --ids 123 456 --out p.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from .bones import KEYS
from .preprocess import read_grey

SIZE, STRIDE = 384, 4
GRID, SCALE = SIZE // STRIDE, 640 / SIZE  # heatmap cells; 640px units per network pixel


def load_marks(*paths):
    """Merge mark files; later files win, so put human marks last."""
    out = {}
    for p in paths:
        if Path(p).exists():
            for i, r in json.loads(Path(p).read_text()).items():
                if r["status"] == "done":
                    # A growth plate that cannot be seen is left out (NaN), never guessed.
                    hidden = r.get("not_visible", [])
                    out[i] = np.array([[np.nan] * 2 if k in hidden else r["points"][k] for k in KEYS], np.float32)
                else:
                    out.pop(i, None)
    return out


class LandmarkNet(nn.Module):
    """ResNet-18 encoder with a light U-Net decoder; one heatmap per bone."""

    def __init__(self, pretrained=True):
        super().__init__()
        r = models.resnet18(weights="DEFAULT" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.enc = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.lat = nn.ModuleList([nn.Conv2d(c, 96, 1) for c in (64, 128, 256, 512)])
        self.mix = nn.ModuleList([nn.Sequential(nn.Conv2d(96, 96, 3, padding=1), nn.GroupNorm(8, 96), nn.ReLU())
                                  for _ in range(3)])
        self.out = nn.Conv2d(96, len(KEYS), 1)

    def forward(self, x):
        x, f = self.stem(x.expand(-1, 3, -1, -1)), []
        for e in self.enc:
            x = e(x)
            f.append(x)
        y = self.lat[3](f[3])
        for k in (2, 1, 0):
            y = self.mix[k](F.interpolate(y, size=f[k].shape[-2:], mode="bilinear", align_corners=False) + self.lat[k](f[k]))
        return self.out(y)


def loss_fn(logits, pts):
    """Cross-entropy between each heatmap and a small Gaussian at the true point (network px)."""
    pts = torch.nan_to_num(pts, nan=-1e4)  # unseen points fall out of view and are not counted
    g = (torch.arange(GRID, device=logits.device) + 0.5) * STRIDE
    dx = (g[None, None] - pts[..., :1]) ** 2
    dy = (g[None, None] - pts[..., 1:]) ** 2
    t = torch.exp(-(dy[..., :, None] + dx[..., None, :]) / (2 * 5.0 ** 2)).flatten(2)
    keep = t.sum(-1) > 1  # points pushed out of view by augmentation do not count
    t = t / t.sum(-1, keepdim=True).clamp_min(1e-6)
    ce = -(t * logits.flatten(2).log_softmax(-1)).sum(-1)
    return (ce * keep).sum() / keep.sum().clamp_min(1)


def decode(logits):
    """Heatmaps -> points in 640px units, and a 0..1 confidence (probability mass near the peak)."""
    b, k = logits.shape[:2]
    p = logits.flatten(2).softmax(-1)
    peak = p.argmax(-1)
    g = torch.arange(GRID, device=logits.device)
    near = (((g[None, None, :, None] - (peak // GRID)[..., None, None]).abs() <= 4)
            & ((g[None, None, None, :] - (peak % GRID)[..., None, None]).abs() <= 4))
    q = p.view(b, k, GRID, GRID) * near
    conf = q.sum((-1, -2))
    c = (g + 0.5) * STRIDE * SCALE
    xy = torch.stack([(q.sum(-2) * c).sum(-1), (q.sum(-1) * c).sum(-1)], -1) / conf[..., None]
    return xy, conf


def augment(img, pts, r):
    a, s = r.normal(0, 18), np.exp(r.normal(0, 0.15))
    if r.random() < 0.05:
        a += 180
    m = cv2.getRotationMatrix2D((320, 320), a, s)
    m[:, 2] += r.uniform(-50, 50, 2)
    if r.random() < 0.5:
        m = m @ np.array([[-1, 0, 639], [0, 1, 0], [0, 0, 1.0]])
    img = cv2.warpAffine(img, m, (640, 640), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
    img = np.clip(img, 0, 1) ** np.exp(r.normal(0, 0.35)) * r.uniform(0.7, 1.2) + r.uniform(-0.05, 0.15)
    if r.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), r.uniform(0.5, 1.8))
    img += r.normal(0, r.uniform(0, 0.04), img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), (pts @ m[:, :2].T + m[:, 2]).astype(np.float32)


def to_input(img):
    small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return (torch.from_numpy(small)[None].float() / 255 - 0.5) / 0.25


@torch.no_grad()
def predict(model, imgs):
    """Average over the image and its mirror image."""
    model.eval()
    x = torch.stack([to_input(i) for i in imgs]).to(next(model.parameters()).device)
    return tuple(t.cpu().numpy() for t in decode((model(x) + model(x.flip(-1)).flip(-1)) / 2))


def predict_any_rotation(model, img):
    """For doubtful films: try all four quarter turns and keep the most confident one."""
    xy, conf = predict(model, [np.ascontiguousarray(np.rot90(img, k)) for k in range(4)])
    k = int(conf.mean(1).argmax())
    p = xy[k]
    for _ in range(k):  # undo one counter-clockwise quarter turn at a time
        p = np.stack([639 - p[:, 1], p[:, 0]], 1)
    return p, conf[k]


def train(a):
    marks = load_marks(*a.marks)
    hold = [i for i in a.hold if i in marks]
    ids = [i for i in marks if i not in hold]
    imgs = {i: read_grey(a.cache / f"{i}.png") for i in marks}
    print(f"{len(ids)} hands for training, {len(hold)} held out", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    r = np.random.default_rng(0)
    torch.manual_seed(0)
    model = LandmarkNet(not a.no_pretrained).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps, pct_start=0.1)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        model.train()
        pick = [ids[j] for j in r.integers(0, len(ids), a.batch)]
        pair = [augment(imgs[i], marks[i], r) for i in pick]
        x = torch.stack([to_input(p[0]) for p in pair]).to(a.device)
        y = torch.from_numpy(np.stack([p[1] for p in pair]) / np.float32(SCALE)).to(a.device)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == a.steps:
            msg = f"step {step}/{a.steps} loss {loss.item():.2f} {time.time() - t0:.0f}s"
            if hold:
                xy, _ = predict(model, [imgs[i] for i in hold])
                d = np.linalg.norm(xy - np.stack([marks[i] for i in hold]), axis=-1)
                msg += f" | held-out error mean {np.nanmean(d):.1f}px, worst {np.nanmax(d):.1f}px"
            print(msg, flush=True)
            torch.save(model.state_dict(), a.out / "best.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "predict"])
    p.add_argument("--marks", nargs="+", default=["annotations/keypoints_ai.json", "annotations/keypoints.json"])
    p.add_argument("--cache", type=Path, default=Path("data/cache/640"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hold", nargs="*", default=[])
    p.add_argument("--ids", nargs="*", default=[])
    p.add_argument("--model", type=Path)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-pretrained", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.mode == "train":
        return train(a)
    model = LandmarkNet(False)
    model.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True))
    model.to(a.device)
    out = {}
    for k in range(0, len(a.ids), 8):
        part = a.ids[k:k + 8]
        xy, conf = predict(model, [read_grey(a.cache / f"{i}.png") for i in part])
        for i, q, c in zip(part, xy, conf):
            out[i] = {"points": {n: [round(float(v), 1) for v in t] for n, t in zip(KEYS, q)},
                      "confidence": {n: round(float(v), 3) for n, v in zip(KEYS, c)}}
    a.out.write_text(json.dumps(out, indent=1))
    print(len(out), "hands predicted")


if __name__ == "__main__":
    main()
