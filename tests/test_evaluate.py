import sys

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from boneage import evaluate
from boneage.model import WholeHandNet


def test_scores_runs_and_blocks_leaks(tmp_path, monkeypatch, capsys):
    for i in range(4):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((64, 64), 40 * i, np.uint8))
    val = pd.DataFrame({"id": list("0123"), "age": [50., 90, 120, 160], "male": [0, 1, 0, 1]})
    for n in ("a", "b"):
        (tmp_path / n).mkdir()
        val.to_csv(tmp_path / n / "val.csv", index=False)
        pd.DataFrame({"id": ["99"], "age": [1.], "male": [0]}).to_csv(tmp_path / n / "train.csv", index=False)
        torch.save({"model": WholeHandNet(False).state_dict(), "backbone": "efficientnet_b0"}, tmp_path / n / "best.pt")
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "a"), str(tmp_path / "b"), "--cache", str(tmp_path), "--device", "cpu"])
    evaluate.main()
    assert "a + b" in capsys.readouterr().out
    val.to_csv(tmp_path / "b" / "train.csv", index=False)
    with pytest.raises(SystemExit, match="overlap"):
        evaluate.main()
