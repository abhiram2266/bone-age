"""Pick the final model on validation X-rays, then score it ONCE on the untouched test X-rays.

    python -m boneage.final choose runs/v2s_640 runs/convnext_640 runs/b0_640 --perbone runs/perbone_v2s
    python -m boneage.final test
    python -m boneage.final outside     (after "test": six-expert RSNA test and Digital Hand Atlas, each once)

Rules, fixed before the last networks finished training:
1. Every combination (plain average) of the networks and the per-bone model is scored on validation.
2. A combination stays in the running if it is not clearly worse than the lowest error
   (95% interval of the paired difference includes zero).
3. Of those, the one with the fewest models wins; ties go to the lower validation error.
4. The test reports that choice, the per-bone model alone and each network alone, whatever the numbers are.
"""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .evaluate import predict as predict_whole, summary
from .perbone import CropDataset, PerBoneNet, predict as predict_bones

OUT = Path("runs/final")


def paired(a, b, seed=0, n=4000):
    """Mean of |a| - |b| over the same hands, with its 95% interval."""
    d = np.abs(a) - np.abs(b)
    boot = np.random.default_rng(seed).choice(d, (n, len(d))).mean(1)
    return float(d.mean()), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))


def pick(errors):
    """errors: {model name: signed errors}. Returns the chosen names and a table of all combinations."""
    rows = {}
    for k in range(1, len(errors) + 1):
        for c in combinations(errors, k):
            rows[c] = np.mean([errors[n] for n in c], 0)
    low = min(rows, key=lambda c: np.abs(rows[c]).mean())
    table = []
    for c, e in rows.items():
        diff, lo, hi = (0.0, 0.0, 0.0) if c == low else paired(e, rows[low])
        table.append({"models": list(c), "MAE": float(np.abs(e).mean()), "worse_by": diff, "low95": lo, "high95": hi,
                      "in_running": lo <= 0})
    best = min((r for r in table if r["in_running"]), key=lambda r: (len(r["models"]), r["MAE"]))
    return best["models"], sorted(table, key=lambda r: r["MAE"])


def load(runs, perbone, part, cache, crops, device):
    """Signed errors of each model on one part of the data; stops if any of it was used for training."""
    df = pd.read_csv(runs[0] / f"{part}.csv", dtype={"id": str})
    for r in [*runs, perbone]:
        if not pd.read_csv(r / f"{part}.csv", dtype={"id": str})["id"].equals(df["id"]):
            raise SystemExit(f"{r}: different split")
        if set(pd.read_csv(r / "train.csv", dtype={"id": str})["id"]) & set(df["id"]):
            raise SystemExit(f"{r}: scored images overlap its training images")
    return score(df, runs, perbone, cache, crops, device)


def score(df, runs, perbone, cache, crops, device):
    age = df["age"].to_numpy()
    err = {r.name: predict_whole(r, df, cache, device) - age for r in runs}
    s = torch.load(perbone / "best.pt", map_location="cpu", weights_only=True)
    m = PerBoneNet(False, s["backbone"])
    m.load_state_dict(s["model"])
    p = predict_bones(m.to(device), DataLoader(CropDataset(df, crops), 8), device)
    err[perbone.name] = p["final"] - age
    return df, err, p


def groups(err, df):
    band = pd.cut(df["age"], [0, 48, 84, 120, 156, 192, 240]).astype(str)
    g = pd.DataFrame({"age_months": band, "sex": np.where(df["male"] == 1, "boys", "girls"), "e": err})
    t = g.groupby(["age_months", "sex"])["e"].agg(n="size", MAE=lambda x: x.abs().mean(), bias="mean").reset_index()
    return t.to_dict("records")


OUTSIDE = {"experts6": ("data/cache/official_test", "data/crops_experts6"), "atlas": ("data/cache/dha", "data/crops_atlas")}


def outside(c, out, device):
    """Hands from outside our split. Nothing is tuned on them: the choice was fixed before this step."""
    runs, bone = [Path(r) for r in c["runs"]], Path(c["perbone"])
    for name, (cache, crops) in OUTSIDE.items():
        done = out / f"{name}_result.json"
        if done.exists():
            print(name, "was already scored; its result stands")
            continue
        df = pd.read_csv(f"data/external/{name}.csv", dtype={"id": str})
        # Atlas ids come from another hospital's numbering, so only RSNA ids can be compared with the training list.
        if name == "experts6" and any(set(pd.read_csv(r / "train.csv", dtype={"id": str})["id"]) & set(df["id"])
                                      for r in [*runs, bone]):
            raise SystemExit("six-expert test films were used for training")
        _, err, p = score(df, runs, bone, cache, crops, device)
        final, age = np.mean([err[n] for n in c["chosen"]], 0), df["age"].to_numpy()
        res = {"when": time.strftime("%Y-%m-%d %H:%M"), "images": len(df), "chosen": c["chosen"],
               "chosen_result": summary(final + age, df), "bias": float(final.mean()),
               "median_error": float(np.median(np.abs(final))),
               "each_model": {n: summary(e + age, df) for n, e in err.items()}, "groups_chosen": groups(final, df)}
        if "reading1" in df:
            r1, r2, guess = df["reading1"] * 12, df["reading2"] * 12, final + age
            res["readers"] = {"reader1_vs_reader2": float((r1 - r2).abs().mean()),
                              "model_vs_reader1": float((guess - r1).abs().mean()),
                              "model_vs_reader2": float((guess - r2).abs().mean())}
        done.write_text(json.dumps(res, indent=1, default=float))
        pd.DataFrame({"id": df["id"], "age": age, "male": df["male"], "final": final + age,
                      **{n: e + age for n, e in err.items()}}).to_csv(out / f"{name}_predictions.csv", index=False)
        print(name, json.dumps(res, indent=1, default=lambda v: round(float(v), 3)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("step", choices=("choose", "test", "outside"))
    a.add_argument("runs", type=Path, nargs="*")
    a.add_argument("--perbone", type=Path, default=Path("runs/perbone_v2s"))
    a.add_argument("--cache", type=Path, default=Path("data/cache/640"))
    a.add_argument("--crops", type=Path, default=Path("data/crops"))
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    choice, result = a.out / "choice.json", a.out / "test_result.json"
    if a.step == "outside":
        if not result.exists():
            raise SystemExit("run the main test first")
        return outside(json.loads(choice.read_text()), a.out, a.device)
    if result.exists():
        raise SystemExit("The final test was already run. Its result stands; the choice can no longer change.")
    if a.step == "choose":
        _, err, _ = load(a.runs, a.perbone, "val", a.cache, a.crops, a.device)
        chosen, table = pick(err)
        choice.write_text(json.dumps({"chosen": chosen, "runs": [r.as_posix() for r in a.runs],
                                      "perbone": a.perbone.as_posix(), "validation": table}, indent=1))
        print(pd.DataFrame(table).round(3).to_string(index=False))
        print("CHOSEN:", " + ".join(chosen))
        return
    c = json.loads(choice.read_text())
    df, err, p = load([Path(r) for r in c["runs"]], Path(c["perbone"]), "test", a.cache, a.crops, a.device)
    final = np.mean([err[n] for n in c["chosen"]], 0)
    age, name = df["age"].to_numpy(), Path(c["perbone"]).name
    q = json.loads((Path(c["perbone"]) / "explanations.json").read_text())["interval"]["factor"]
    scale = (p["weights"] * p["spread"]).sum(1) + np.sqrt((p["weights"] * (p["ages"] - p["final"][:, None]) ** 2).sum(1))
    res = {"when": time.strftime("%Y-%m-%d %H:%M"), "images": len(df), "chosen": c["chosen"],
           "chosen_result": summary(final + age, df), "each_model": {n: summary(e + age, df) for n, e in err.items()},
           "median_error": float(np.median(np.abs(final))), "over_24_months": int((np.abs(final) > 24).sum()),
           "perbone_minus_chosen": paired(err[name], final),
           "range_coverage": float((np.abs(err[name]) <= q * scale).mean()),
           "groups_chosen": groups(final, df), "groups_perbone": groups(err[name], df)}
    result.write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame({"id": df["id"], "age": age, "male": df["male"], "final": final + age,
                  **{n: e + age for n, e in err.items()}}).to_csv(a.out / "test_predictions.csv", index=False)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 3)))


if __name__ == "__main__":
    main()
