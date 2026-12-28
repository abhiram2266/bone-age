import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from boneage.sex import WeightTable, fair_weights, parser, report, train


def skewed(n=6000):
    """Ages where the share of boys swings, like the real data."""
    r = np.random.default_rng(0)
    age = r.uniform(24, 200, n)
    return age, (r.random(n) < np.where(age > 144, 0.8, 0.35)).astype(int)


def test_weights_balance_the_sexes_at_every_age():
    age, male = skewed()
    w = WeightTable(age, male)(age, male)
    for y in range(3, 16):
        m = age // 12 == y
        assert w[m & (male == 1)].sum() == pytest.approx(w[m & (male == 0)].sum())


def test_each_source_is_balanced_alone():
    age, male = skewed()
    d = pd.DataFrame({"age": age, "male": male, "source": np.where(np.arange(len(age)) % 3, "hands", "wrists")})
    d["w"] = fair_weights(d)
    for _, g in d[d.age > 36].groupby(["source", d.age // 12]):
        assert g.w[g.male == 1].sum() == pytest.approx(g.w[g.male == 0].sum(), rel=0.02)


def test_guessing_from_age_alone_scores_half():
    age, male = skewed()
    r = report(np.where(age > 144, 0.8, 0.35), male, age)
    assert r["unweighted"] > 0.65 and r["accuracy"] == pytest.approx(0.5, abs=0.01)
    assert report(np.where(male == 1, 0.9, 0.1), male, age)["accuracy"] == 1


def test_learns_and_resumes(tmp_path):
    cache, r = tmp_path / "cache", np.random.default_rng(0)
    cache.mkdir()
    rows = ["id,boneage,male"]
    for i in range(80):
        cv2.imwrite(str(cache / f"{i}.png"), np.clip(r.normal(200 if i % 2 else 40, 9, (64, 64)), 0, 255).astype(np.uint8))
        rows.append(f"{i},{int(r.integers(100, 140))},{bool(i % 2)}")
    (tmp_path / "l.csv").write_text("\n".join(rows))
    pd.DataFrame({"id": ["0", "1"], "patient": 1, "age": 120.0, "male": [0, 1], "cache": str(cache)}).to_csv(tmp_path / "w.csv", index=False)
    args = ["--wrists", str(tmp_path / "w.csv"), "--csv", str(tmp_path / "l.csv"), "--cache", str(cache), "--out", str(tmp_path / "run"), "--epochs", "6",
            "--workers", "0", "--no-pretrained", "--accum", "1", "--ema", "0.5"]
    train(parser().parse_args(args))
    assert torch.load(tmp_path / "run/best.pt", weights_only=True)["val"]["accuracy"] == 1
    with pytest.raises(SystemExit):
        train(parser().parse_args(args))
    train(parser().parse_args(args + ["--resume"]))


def test_outline_keeps_the_hand_and_drops_the_corners():
    from boneage.bones import GUIDE_POINTS
    from boneage.check_sex import outline
    m = outline(GUIDE_POINTS)
    assert all(m[int(y), int(x)] for x, y in GUIDE_POINTS.values())
    assert not (m[5, 5] or m[5, -5] or m[-5, -5]) and 0.2 < m.mean() < 0.8
