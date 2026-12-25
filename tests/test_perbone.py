import cv2
import numpy as np
import pandas as pd
import torch

from boneage.bones import KEYS
from boneage.perbone import N, PerBoneNet, loss_fn, parser, train


def test_result_is_exactly_the_weighted_sum_and_bones_are_independent():
    torch.manual_seed(0)
    net = PerBoneNet(True, "efficientnet_b0").eval()  # an untrained network outputs almost nothing
    x, sex = torch.randn(2, N, 1, 64, 64), torch.ones(2, 1)
    with torch.no_grad():
        final, ages, w, _ = net(x, sex)
        assert torch.allclose(final, (w * ages).sum(-1)) and torch.allclose(w.sum(-1), torch.ones(2))
        y = x.clone()
        y[:, 3] = torch.randn(2, 1, 64, 64)  # change one bone only
        ages2 = net(y, sex)[1]
        others = [i for i in range(N) if i != 3]
        assert torch.allclose(ages[:, others], ages2[:, others], atol=1e-3)
        assert not torch.allclose(ages[:, 3], ages2[:, 3], atol=1e-3)
        keep = torch.ones(2, N, dtype=torch.bool)
        keep[:, 5] = False
        assert (net(x, sex, keep)[2][:, 5] == 0).all()


def test_bones_are_independent_while_training_too():
    torch.manual_seed(0)
    net = PerBoneNet(True, "efficientnet_b0")
    net.eval()
    net.train()
    x, sex = torch.randn(2, N, 1, 64, 64), torch.ones(2, 1)
    y = x.clone()
    y[:, 3] = 3 * torch.randn(2, 1, 64, 64) + 1
    before = {k: v.clone() for k, v in net.named_buffers()}
    with torch.no_grad():
        torch.manual_seed(1)  # same random dropout both times
        a = net(x, sex)[1]
        torch.manual_seed(1)
        b = net(y, sex)[1]
    others = [i for i in range(N) if i != 3]
    assert torch.allclose(a[:, others], b[:, others], atol=1e-3)
    assert not torch.allclose(a[:, 3], b[:, 3], atol=1e-3)
    assert all(torch.equal(v, before[k]) for k, v in net.named_buffers())


def test_hidden_bones_do_not_affect_the_loss():
    ages, spread, t = torch.full((1, N), 100.0), torch.full((1, N), 10.0), torch.tensor([100.0])
    keep = torch.ones(1, N, dtype=torch.bool)
    keep[0, 2] = False
    a = loss_fn(t, ages, spread, t, keep)
    ages[0, 2] = 9999
    assert a == loss_fn(t, ages, spread, t, keep)


def test_train_and_resume(tmp_path):
    r = np.random.default_rng(0)
    (tmp_path / "crops").mkdir()
    ids = [str(i) for i in range(14)]
    for i in ids:
        cv2.imwrite(str(tmp_path / "crops" / f"{i}.png"), r.integers(0, 255, (48, 48 * N), np.uint8))
    (tmp_path / "crops" / "missing.json").write_text('{"1": ["ulna"], "9": ["dp5", "mc1"]}')
    df = pd.DataFrame({"id": ids, "age": r.uniform(20, 200, 14), "male": [0, 1] * 7})
    for n, d in (("train", df[:8]), ("val", df[8:12]), ("test", df[12:])):
        d.to_csv(tmp_path / f"{n}.csv", index=False)
    a = ["--splits", str(tmp_path), "--crops", str(tmp_path / "crops"), "--out", str(tmp_path / "run"), "--epochs", "2",
         "--workers", "0", "--no-pretrained", "--backbone", "efficientnet_b0"]
    assert np.isfinite(train(parser().parse_args(a)))
    train(parser().parse_args(a + ["--resume"]))
    assert set(KEYS) == set(__import__("json").loads((tmp_path / "run/log.jsonl").read_text().splitlines()[0])["bones"])
