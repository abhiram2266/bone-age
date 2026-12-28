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
from .model import AGE_MEAN, AGE_STD, WholeHandNet
from .perbone import N, PerBoneNet
from .preprocess import normalise
from .sex import SexNet
from .sex_final import logit, squash

SURE = 0.8        # bone finder confidence needed for a bone to get a vote
MIN_BONES = 7     # fewer than this and no per-bone result is given
NAMES = {k: n for k, n, _ in BONES}


def years(months):
    m = int(round(months))
    y, m = divmod(m, 12)
    return f"{y} year{'s' * (y != 1)} {m} month{'s' * (m != 1)}"


def _png(img):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", img)[1]).decode()


class Analyser:
    def __init__(self, landmarks, perbone, wholehand=(), device="cpu", sex=None):
        """sex: the choice.json written by sex_final, or None. Without it the sex must always be given."""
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
        self.sex_nets, self.sex_rule = [], None
        if sex:
            self.sex_rule = json.loads(Path(sex).read_text())
            for run in self.sex_rule["runs"]:
                s = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
                m = SexNet(False, s["backbone"])
                m.load_state_dict(s["model"])
                self.sex_nets.append(m.to(device).eval())
        checks = Path(perbone) / "explanations.json"
        self.checks = json.loads(checks.read_text()) if checks.exists() else None

    def _whole(self, x):
        """Average age of the whole-hand networks, as (girl, boy). The picture is only read once per network."""
        ages = []
        for m in self.whole:
            for v in (x, x.flip(-1)):
                f = m.features(v.expand(-1, 3, -1, -1))
                f = m.pool(f).flatten(1)
                ages.append([float(m.head(torch.cat([f, m.sex(torch.tensor([[s]], device=self.device))], 1)))
                             * AGE_STD + AGE_MEAN for s in (0.0, 1.0)])
        return np.mean(ages, 0)

    def _p_male(self, x):
        z = [logit(squash((float(m(x)) + float(m(x.flip(-1)))) / 2)) for m in self.sex_nets]
        return float(squash(np.mean(z) / self.sex_rule["temperature"]))

    @torch.no_grad()
    def __call__(self, film, male=None):
        """film: greyscale original. male: True or False, or None to read it from the X-ray."""
        if male is None and not self.sex_nets:
            raise ValueError("choose girl or boy, because the boy-or-girl model is not installed")
        small = normalise(film)
        xy, conf = (v[0] for v in predict(self.finder, [small]))
        if conf.min() < 0.95:
            xy, conf = predict_any_rotation(self.finder, small)
        found = conf >= SURE
        out = {"image": _png(small), "main_months": None, "sex": None, "warnings": [], "age_months": None, "bones": []}
        missing = [NAMES[k] for k, f in zip(KEYS, found) if not f]
        if found.sum() < MIN_BONES:
            out["warnings"].append(f"Only {int(found.sum())} of {N} bones could be found, which is too few. "
                                   "Is this a clear, front-on X-ray of one hand and wrist?")
            return out
        x = ((torch.from_numpy(small)[None, None].float() / 255 - 0.5) / 0.25).to(self.device)
        out["sex"] = {"from_xray": male is None}
        if male is None:
            p = self._p_male(x)
            male, conf_sex = p > 0.5, max(p, 1 - p)
            out["sex"].update(confidence=conf_sex, sure=conf_sex >= self.sex_rule["sure_from"])
        out["sex"]["male"] = bool(male)
        whole = None
        if self.whole:
            girl_boy = self._whole(x)
            whole = float(girl_boy[int(male)])
            out["sex"]["other_months"] = float(girl_boy[1 - int(male)])
        sex = torch.tensor([[float(male)]], device=self.device)
        crops = cut(film, xy)
        x = torch.from_numpy(crops).float()[:, None] / 255
        x = (x - x.mean((-1, -2), keepdim=True)) / x.std((-1, -2), keepdim=True).clamp_min(0.02)
        final, ages, weights, spread = (v[0].cpu().numpy() for v in self.bones(
            x[None].to(self.device), sex, torch.from_numpy(found)[None].to(self.device)))
        final = float(final)
        film_heat, bone_heat = pictures(heat(self.bones, x.to(self.device), sex), xy, found)
        out["heat"] = _png(film_heat)
        out["age_months"] = final  # the 13 bones; the explanation adds up to this
        out["main_months"] = final if whole is None else whole  # the more accurate reading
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
                out["warnings"].append(f"The bones read one by one give {years(final)}, far from the main result. "
                                       "Treat this result with caution.")
        if out["sex"]["from_xray"] and out["main_months"] < 60:
            out["warnings"].append("Under 5 years, telling girls from boys is harder: about 9 in 10 were right in tests. "
                                   "Choose girl or boy yourself if you can.")
        if missing:
            out["warnings"].append("Not found clearly, so given no vote: " + ", ".join(missing) + ".")
        out["summary"] = self.summary(out)
        return out

    @staticmethod
    def summary(r):
        b = [x for x in r["bones"] if x["found"]]
        w = [x["weight"] for x in b]
        t = [f"Read one by one, the bones give {years(r['age_months'])}.",
             f"That combines {len(b)} bones, each with {min(w):.0%} to {max(w):.0%} of the vote."]
        up, down = max(b, key=lambda x: x["effect_months"]), min(b, key=lambda x: x["effect_months"])
        if up["effect_months"] >= 0.05:
            t.append(f"{up['name']} raised that the most (+{up['effect_months']:.1f} months).")
        if down["effect_months"] <= -0.05:
            t.append(f"{down['name']} lowered it the most (\u2212{-down['effect_months']:.1f} months).")
        return " ".join(t)
