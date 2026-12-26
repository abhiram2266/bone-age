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


def test_outside_waits_for_the_main_test(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["final", "outside", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="main test first"):
        final.main()


def test_outside_scores_once_and_compares_readers(tmp_path, monkeypatch, capsys):
    import json

    import pandas as pd
    (tmp_path / "data/external").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    for r in ("w", "b"):
        (tmp_path / r).mkdir()
        pd.DataFrame({"id": ["99"]}).to_csv(tmp_path / r / "train.csv", index=False)
    d = pd.DataFrame({"id": ["1", "2"], "age": [120.0, 60.0], "male": [1, 0]})
    d.to_csv("data/external/experts6.csv", index=False)
    d.assign(reading1=[9.5, 5], reading2=[10.5, 5]).to_csv("data/external/atlas.csv", index=False)
    monkeypatch.setattr(final, "score", lambda df, *a: (df, {"w": np.array([2.0, -4.0]), "b": np.array([9.0, 9.0])}, None))
    c = {"runs": ["w"], "perbone": "b", "chosen": ["w"]}
    final.outside(c, tmp_path, "cpu")
    r = json.loads((tmp_path / "atlas_result.json").read_text())
    assert r["chosen_result"]["MAE"] == 3 and r["bias"] == -1 and r["readers"]["reader1_vs_reader2"] == 6
    assert r["readers"]["model_vs_reader1"] == 6  # 122 against 114, and 56 against 60
    final.outside(c, tmp_path, "cpu")
    assert capsys.readouterr().out.count("already scored") == 2
