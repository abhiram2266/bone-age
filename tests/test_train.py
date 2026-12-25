import cv2
import numpy as np
import pytest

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
