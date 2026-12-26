"""Heat maps: which part of each bone picture the per-bone model relied on.

    python -m boneage.heat runs/perbone_v2s      test on validation hands that the heat is truthful

The heat of a spot is its activation times its gradient on a 10 x 10 grid: how strongly the bone's age depends
on what the network sees there. Heat is comparable inside one bone, not between bones.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .bones import KEYS
from .crops import PX, transforms

LAYER = 6  # number of feature blocks before the map is read (one cell = 16 px)


def heat(model, x, male):
    """x: (13, 1, H, W) normalised crops of one hand, male: (1, 1) -> (13, 10, 10), each bone scaled to 0..1"""
    n = len(KEYS)
    with torch.no_grad():
        h = model.features[:LAYER](x.expand(-1, 3, -1, -1))
    with torch.enable_grad():
        h = h.detach().requires_grad_(True)
        f = model.features[LAYER:](h).mean((-1, -2))
        z = model.head(torch.cat([f, model.bone.weight, model.sex(male.float()).expand(n, -1)], -1))
        g, = torch.autograd.grad(z[:, 0].sum(), h)
    m = (h * g).sum(1).abs().detach()
    return (m / m.amax((-1, -2), keepdim=True).clamp_min(1e-9)).cpu().numpy()


def _colour(v):
    """0..1 -> transparent (cold) to bright yellow (hot), as BGRA."""
    v = np.clip(v, 0, 1)
    c = cv2.applyColorMap((60 + 185 * v).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return np.dstack([c, (np.clip((v - 0.08) / 0.4, 0, 1) * 225).astype(np.uint8)])


def _large(m):
    """Full size, smoothed by about one grid cell: finer detail than that would be false."""
    m = cv2.GaussianBlur(cv2.resize(m, (PX, PX), interpolation=cv2.INTER_CUBIC), (0, 0), 9)
    return np.clip(m / max(float(m.max()), 1e-9), 0, 1)


def pictures(maps, points640, found):
    """-> one overlay for the 640 px film, and one per bone picture (BGRA)."""
    film = np.zeros((640, 640), np.float32)
    edge = np.minimum(np.arange(PX), np.arange(PX)[::-1]) / 16  # soft border, so no square outlines show
    edge = np.clip(np.minimum.outer(edge, edge), 0, 1).astype(np.float32)
    for m, t, f in zip(maps, transforms(points640), found):
        if f:
            film = np.maximum(film, cv2.warpAffine(_large(m) * edge, t, (640, 640),
                                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    return _colour(film), [_colour(_large(m)) for m in maps]


def hiding_test(run, crops="data/crops", hands=12, share=0.2, seed=5):
    """Hide the hottest, coldest, central or a random part of every bone picture; how far does its age move?"""
    from .perbone import AGE_MEAN, AGE_STD, N, CropDataset, PerBoneNet
    s = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
    model = PerBoneNet(False, s["backbone"])
    model.load_state_dict(s["model"])
    model.eval().requires_grad_(False)
    df = pd.read_csv(Path(run) / "val.csv", dtype={"id": str}).sample(hands, random_state=seed)
    r = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(PX), torch.arange(PX), indexing="ij")
    centre = -((yy - PX / 2) ** 2 + (xx - PX / 2) ** 2).float().expand(N, PX, PX)
    big = lambda m: F.interpolate(m[:, None], size=(PX, PX), mode="bicubic", align_corners=False)[:, 0]
    moves = {k: [] for k in ("hottest", "centre", "random", "coldest")}
    for x, male, _, keep in CropDataset(df, crops):
        male = male[None]

        @torch.no_grad()
        def ages(y):
            f = model.features(y.expand(-1, 3, -1, -1)).mean((-1, -2))
            z = model.head(torch.cat([f, model.bone.weight, model.sex(male).expand(N, -1)], -1))
            return z[:, 0] * AGE_STD + AGE_MEAN
        h = torch.from_numpy(np.stack([_large(m) for m in heat(model, x, male)]))  # exactly what is drawn
        base = ages(x)
        for k, order in (("hottest", h), ("coldest", -h), ("centre", centre), ("random", big(torch.rand(N, 5, 5, generator=r)))):
            rank = order.flatten(1).argsort(1).argsort(1).view(N, PX, PX) / PX ** 2
            moves[k].append(float((ages(x * (rank < 1 - share)[:, None]) - base).abs()[keep].mean()))
    m = {k: np.array(v) for k, v in moves.items()}
    return {"hands": hands, "hidden_share": share, "months_moved": {k: float(v.mean()) for k, v in m.items()},
            "hottest_beats": {k: float((m["hottest"] > m[k]).mean()) for k in m if k != "hottest"}}


if __name__ == "__main__":
    torch.set_num_threads(6)
    out = hiding_test(sys.argv[1])
    (Path(sys.argv[1]) / "heat_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
