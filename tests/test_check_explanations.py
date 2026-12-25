import numpy as np

from boneage.bones import KEYS
from boneage.check_explanations import interval, interval_test, removal_test, without


def fake(n=4000, seed=0):
    """Hands whose bones have truly different reliability, weighted by that reliability."""
    r = np.random.default_rng(seed)
    target = r.uniform(20, 220, n)
    spread = np.tile(np.linspace(3, 30, len(KEYS)), (n, 1)) * r.uniform(.5, 2, (n, 1))
    ages = target[:, None] + r.laplace(0, spread)
    w = 1 / spread
    w /= w.sum(1, keepdims=True)
    return {"ages": ages, "weights": w, "spread": spread, "target": target, "final": (w * ages).sum(1),
            "keep": np.ones_like(w, bool)}


def test_removing_nothing_changes_nothing():
    p = fake()
    assert np.allclose(without(p, np.zeros_like(p["keep"])), p["final"])


def test_important_bones_matter_more():
    t = removal_test(fake(), 3)
    assert t["highest weight"]["error"] > t["random"]["error"] > t["lowest weight"]["error"]


def test_range_covers_what_it_promises():
    t = interval_test(fake())
    assert 0.87 < t["coverage"] < 0.93 and t["error_when_unsure"] > t["error_when_confident"]


def test_app_range_is_set_on_all_hands():
    p = fake(1000)
    t = interval(p, splits=20)
    scale = (p["weights"] * p["spread"]).sum(1) + np.sqrt((p["weights"] * (p["ages"] - p["final"][:, None]) ** 2).sum(1))
    assert 0.9 <= (np.abs(p["final"] - p["target"]) <= t["factor"] * scale).mean() < 0.905
    assert 0.87 < t["coverage"] < 0.93
