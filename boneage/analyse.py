"""One X-ray in, one explained result out. All wording comes from measured values."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .bones import BONES, KEYS
from .crops import cut
from .heat import heat, pictures
from .landmarks import LandmarkNet, predict, predict_any_rotation
from .model import WholeHandNet
from .perbone import N, PerBoneNet
from .preprocess import normalise

SURE = 0.8        # bone finder confidence needed for a bone to get a vote
MIN_BONES = 7     # fewer than this and no per-bone result is given
NAMES = {k: n for k, n, _ in BONES}


def years(months):
    m = int(round(months))
    return f"{m // 12} years {m % 12} months"


def _png(img):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


class Analyser:
    def __init__(self, landmarks, perbone, wholehand=(), device="cpu"):
        self.device = device
        self.finder = LandmarkNet(False)
        self.finder.load_state_dict(torch.load(landmarks, map_location="cpu", weights_only=True))
        self.finder.to(device).eval()
        s = torch.load(Path(perbone) / "best.pt", map_location="cpu", weights_only=True)
        self.bones = PerBoneNet(False, s["backbone"])
        self.bones.load_state_dict(s["model"])
        self.bones.to(device).eval()
        self.whole = []
        for run in wholehand:
            s = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
            m = WholeHandNet(False, s["backbone"])
            m.load_state_dict(s["model"])
            self.whole.append(m.to(device).eval())
        checks = Path(perbone) / "explanations.json"
        self.checks = json.loads(checks.read_text()) if checks.exists() else None

    @torch.no_grad()
    def __call__(self, film, male):
        """film: greyscale original. male: True or False."""
        small = normalise(film)
        xy, conf = (v[0] for v in predict(self.finder, [small]))
        if conf.min() < 0.95:
            xy, conf = predict_any_rotation(self.finder, small)
        found = conf >= SURE
        sex = torch.tensor([[float(male)]], device=self.device)
        whole = None
        if self.whole:
            x = ((torch.from_numpy(small)[None, None].float() / 255 - 0.5) / 0.25).to(self.device)
            whole = float(np.mean([(float(m(x, sex)) + float(m(x.flip(-1), sex))) / 2 for m in self.whole]))
        out = {"image": _png(small), "whole_hand_months": whole, "warnings": [], "age_months": None, "bones": []}
        missing = [NAMES[k] for k, f in zip(KEYS, found) if not f]
        if found.sum() < MIN_BONES:
            out["warnings"].append(f"Only {int(found.sum())} of {N} bones could be found, which is too few. "
                                   "Is this a clear, front-on X-ray of one hand and wrist?")
            return out
        crops = cut(film, xy)
        x = torch.from_numpy(crops).float()[:, None] / 255
        x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(0.02)
        final, ages, weights, spread = (v[0].cpu().numpy() for v in self.bones(
            x[None].to(self.device), sex, torch.from_numpy(found)[None].to(self.device)))
        final = float(final)
        film_heat, bone_heat = pictures(heat(self.bones, x.to(self.device), sex), xy, found)
        out["heat"] = _png(film_heat)
        out["age_months"] = final
        for n, k in enumerate(KEYS):
            f = bool(found[n])
            out["bones"].append({
                "key": k, "name": NAMES[k], "found": f, "x": float(xy[n, 0]), "y": float(xy[n, 1]),
                "age_months": float(ages[n]) if f else None, "weight": float(weights[n]) if f else 0.0,
                # exact share of the result: these add up to zero over all bones
                "effect_months": float(weights[n] * (ages[n] - final)) if f else 0.0,
                "heat": _png(bone_heat[n]) if f else None,
                "crop": _png(cv2.normalize(crops[n], None, 0, 255, cv2.NORM_MINMAX))})
        if self.checks:
            w = weights
            scale = float((w * spread).sum() + np.sqrt((w * (ages - final) ** 2).sum()))
            half = self.checks["interval"]["factor"] * scale
            out["range_months"] = [max(0.0, final - half), final + half]
            if whole is not None and abs(whole - final) > half:
                out["warnings"].append(f"The separate whole-hand check gives {years(whole)}, outside the expected range. "
                                       "Treat this result with caution.")
        if missing:
            out["warnings"].append("Not found clearly, so given no vote: " + ", ".join(missing) + ".")
        out["summary"] = self.summary(out)
        return out

    @staticmethod
    def summary(r):
        b = [x for x in r["bones"] if x["found"]]
        w = [x["weight"] for x in b]
        t = [f"Estimated bone age: {years(r['age_months'])}.",
             f"It combines {len(b)} bones, each with {min(w):.0%} to {max(w):.0%} of the vote."]
        up, down = max(b, key=lambda x: x["effect_months"]), min(b, key=lambda x: x["effect_months"])
        if up["effect_months"] >= 0.05:
            t.append(f"{up['name']} raised the result the most (+{up['effect_months']:.1f} months).")
        if down["effect_months"] <= -0.05:
            t.append(f"{down['name']} lowered it the most (\u2212{-down['effect_months']:.1f} months).")
        return " ".join(t)
