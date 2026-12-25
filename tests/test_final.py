import sys

import numpy as np
import pytest

from boneage import final


def test_simplest_model_wins_a_tie():
    r = np.random.default_rng(0)
    e = r.normal(0, 7, 1200)
    assert len(final.pick({"a": e, "b": e + r.normal(0, .1, 1200)})[0]) == 1


def test_a_real_gain_is_kept():
    r = np.random.default_rng(0)
    assert final.pick({"a": r.normal(0, 7, 1200), "b": r.normal(0, 7, 1200)})[0] == ["a", "b"]


def test_bad_model_is_never_chosen():
    r = np.random.default_rng(0)
    assert final.pick({"good": r.normal(0, 5, 1200), "bad": r.normal(0, 40, 1200)})[0] == ["good"]


def test_final_test_cannot_run_twice(tmp_path, monkeypatch):
    (tmp_path / "test_result.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["final", "test", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="already run"):
        final.main()
