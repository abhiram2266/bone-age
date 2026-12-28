"""Fix the final boy-or-girl model on validation X-rays, then score it ONCE on hands it has never seen.

    python -m boneage.sex_final choose runs/sex runs/sex_v2s
    python -m boneage.sex_final test

"choose" also sets, on validation only, how much to soften the confidence ("temperature") and when to say "not sure".
"test" scores our held-out hands, the six-expert films and the Digital Hand Atlas. It also measures the bone age error
when the predicted sex replaces the true one.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .check_sex import load
from .data import HandDataset
from .evaluate import predict as predict_age
from .final import paired
from .sex import predict, report

OUT = Path("runs/sex_final")
SURE = 0.95  # the app only names the sex without a warning from this confidence up
SETS = {"heldout": ("runs/sex/test.csv", "data/cache/640"), "experts6": ("data/external/experts6.csv", "data/cache/official_test"),
        "atlas": ("data/external/atlas.csv", "data/cache/dha")}


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def squash(z):
    return 1 / (1 + np.exp(-np.asarray(z, float)))


def fit_temperature(z, male):
    """The one number that makes the stated confidence match how often the answer is right."""
    t = np.linspace(0.5, 5, 451)
    loss = [-np.log(np.where(male == 1, squash(z / v), squash(-z / v)).clip(1e-9)).mean() for v in t]
    return float(t[int(np.argmin(loss))])


def trust(p, male):
    """How often the answer is right, for sure and unsure answers."""
    conf, ok = np.maximum(p, 1 - p), (p > 0.5) == (male == 1)
    out = {}
    for name, m in (("sure", conf >= SURE), ("not_sure", conf < SURE)):
        out[name] = {"n": int(m.sum()), "right": float(ok[m].mean()) if m.any() else None,
                     "stated": float(conf[m].mean()) if m.any() else None}
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("choose", "test"))
    a.add_argument("runs", type=Path, nargs="*")
    a = a.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    choice = OUT / "choice.json"
    if a.step == "choose":
        if list(OUT.glob("*_result.json")):
            raise SystemExit("already tested; the choice can no longer change")
        d = [pd.read_csv(r / "val_predictions.csv", dtype={"id": str}) for r in a.runs]
        if not all(x["id"].equals(d[0]["id"]) for x in d):
            raise SystemExit("different validation films")
        z, male = np.mean([logit(x["p_male"]) for x in d], 0), d[0]["male"].to_numpy()
        t = fit_temperature(z, male)
        p = squash(z / t)
        c = {"runs": [r.as_posix() for r in a.runs], "temperature": t, "sure_from": SURE,
             "validation": report(p, male, d[0]["age"]), "trust": trust(p, male)}
        choice.write_text(json.dumps(c, indent=1))
        return print(json.dumps(c, indent=1))

    c, device = json.loads(choice.read_text()), "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.22)  # leaves room for a training run on the same card
    age_runs = [Path("runs") / n for n in json.loads(Path("runs/final/choice.json").read_text())["chosen"]]
    for name, (csv, cache) in SETS.items():
        done = OUT / f"{name}_result.json"
        if done.exists():
            print(name, "was already scored; its result stands")
            continue
        df = pd.read_csv(csv, dtype={"id": str})
        if name != "atlas":  # atlas ids are another hospital's numbering
            for r in map(Path, c["runs"]):
                if set(pd.read_csv(r / "train.csv", dtype={"id": str})["id"]) & set(df["id"]):
                    raise SystemExit(f"{r} was trained on films in {name}")
        z = np.mean([logit(predict(load(r, device), DataLoader(HandDataset(df, cache), 4), device)[0]) for r in c["runs"]], 0)
        p, male, age = squash(z / c["temperature"]), df["male"].to_numpy(), df["age"].to_numpy()
        # Bone age read twice, once as a girl and once as a boy.
        both = np.stack([np.mean([predict_age(r, df.assign(male=s), Path(cache), device, batch=2) for r in age_runs], 0) for s in (0, 1)], 1)
        n = np.arange(len(df))
        true, guess = both[n, male], both[n, (p > 0.5).astype(int)]
        wrong = (p > 0.5) != (male == 1)
        res = {"when": time.strftime("%Y-%m-%d %H:%M"), "images": len(df), "wrong": int(wrong.sum()), **report(p, male, age),
               "trust": trust(p, male),
               "bone_age": {"MAE_true_sex": float(np.abs(true - age).mean()), "MAE_predicted_sex": float(np.abs(guess - age).mean()),
                            "worse_by": paired(guess - age, true - age),
                            "shift_when_sex_is_wrong": float(np.abs(guess - true)[wrong].mean()) if wrong.any() else None,
                            "girl_vs_boy_difference": float(np.abs(both[:, 1] - both[:, 0]).mean())}}
        done.write_text(json.dumps(res, indent=1, default=float))
        pd.DataFrame({"id": df["id"], "age": age, "male": male, "p_male": p, "age_as_girl": both[:, 0],
                      "age_as_boy": both[:, 1]}).to_csv(OUT / f"{name}_predictions.csv", index=False)
        print(name, json.dumps(res, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
