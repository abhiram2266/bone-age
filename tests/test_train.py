import cv2
import numpy as np
import pytest
import torch

from boneage.train import parser, train


@pytest.mark.parametrize("backbone", ["efficientnet_b0", "efficientnet_v2_s", "convnext_tiny"])
def test_train_and_resume_on_synthetic_images(tmp_path, backbone):
    cache = tmp_path / "cache"
    cache.mkdir()
    r = np.random.default_rng(0)
    rows = ["id,boneage,male"]
    for i in range(40):
        age = int(r.integers(12, 220))
        cv2.imwrite(str(cache / f"{i}.png"), np.full((64, 64), age, np.uint8))
        rows.append(f"{i},{age},{bool(i % 2)}")
    csv = tmp_path / "l.csv"
    csv.write_text("\n".join(rows))
    args = ["--csv", str(csv), "--cache", str(cache), "--out", str(tmp_path / "run"),
            "--epochs", "2", "--workers", "0", "--no-pretrained", "--backbone", backbone]
    assert np.isfinite(train(parser().parse_args(args)))
    assert (tmp_path / "run/best.pt").exists()
    with pytest.raises(SystemExit):
        train(parser().parse_args(args))
    train(parser().parse_args(args + ["--resume"]))


def test_start_from_other_weights(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    r = np.random.default_rng(0)
    rows = ["id,boneage,male"]
    for i in range(40):
        age = int(r.integers(12, 220))
        cv2.imwrite(str(cache / f"{i}.png"), np.full((64, 64), age, np.uint8))
        rows.append(f"{i},{age},{bool(i % 2)}")
    csv = tmp_path / "l.csv"
    csv.write_text("\n".join(rows))
    base = ["--csv", str(csv), "--cache", str(cache), "--workers", "0", "--no-pretrained", "--backbone", "efficientnet_b0"]
    train(parser().parse_args(base + ["--epochs", "1", "--out", str(tmp_path / "a")]))
    init = ["--epochs", "1", "--lr", "1e-12", "--init", str(tmp_path / "a/best.pt")]
    train(parser().parse_args(base + init + ["--out", str(tmp_path / "b")]))
    a, b = (torch.load(tmp_path / d / "best.pt", weights_only=True)["model"] for d in "ab")
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a if k.startswith("head") and k.endswith("weight"))

    # Weights that have already seen a validation film must be refused.
    seen = (tmp_path / "a/val.csv").read_text().splitlines()[1]
    with open(tmp_path / "a/train.csv", "a") as f:
        f.write(seen + "\n")
    with pytest.raises(SystemExit, match="validation or test"):
        train(parser().parse_args(base + init + ["--out", str(tmp_path / "c")]))
