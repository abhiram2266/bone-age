import numpy as np
import torch

from boneage.landmarks import GRID, SCALE, STRIDE, LandmarkNet, augment, decode, loss_fn


def test_decode_recovers_points_and_loss_prefers_them():
    pts = torch.tensor(np.random.default_rng(0).uniform(60, 580, (2, 13, 2)), dtype=torch.float32)
    g = (torch.arange(GRID) + 0.5) * STRIDE * SCALE
    d = (g[None, None, :, None] - pts[..., 1, None, None]) ** 2 + (g[None, None, None, :] - pts[..., 0, None, None]) ** 2
    good = -d / (2 * 8.3 ** 2)
    xy, conf = decode(good)
    assert (xy - pts).abs().max() < 0.6 and conf.min() > 0.9
    assert loss_fn(good, pts / SCALE) < loss_fn(good.roll(5, -1), pts / SCALE)


def test_augment_moves_points_with_the_image():
    r = np.random.default_rng(1)
    for _ in range(20):
        img = np.zeros((640, 640), np.uint8)
        img[295:306, 355:366] = 255
        out, p = augment(img, np.array([[360, 300]], np.float32), r)
        o = out.astype(float) - np.median(out)
        ys, xs = np.where(o > 0.6 * o.max())
        assert np.hypot(xs.mean() - p[0, 0], ys.mean() - p[0, 1]) < 2


def test_network_output_shape():
    assert LandmarkNet(False)(torch.zeros(1, 1, 384, 384)).shape == (1, 13, GRID, GRID)


def test_unseen_points_do_not_affect_training():
    x = torch.randn(1, 13, GRID, GRID, requires_grad=True)
    pts = torch.full((1, 13, 2), 200.0)
    pts[0, 4] = float("nan")
    loss = loss_fn(x, pts)
    loss.backward()
    assert torch.isfinite(loss) and x.grad[0, 4].abs().sum() == 0 and x.grad[0, 3].abs().sum() > 0


def test_rotated_films_map_back_to_the_right_place(monkeypatch):
    from boneage import landmarks
    img = np.zeros((640, 640), np.uint8)
    img[100, 500] = 255  # x=500, y=100

    def fake(_, imgs):  # finds the bright pixel; most confident on the third view
        pts = [np.argwhere(i == 255)[0][::-1] for i in imgs]
        return np.array([[p] for p in pts], float), np.array([[.1], [.2], [.9], [.3]])[:len(imgs)]
    for best in range(4):
        conf = np.full((4, 1), .1)
        conf[best] = .9
        monkeypatch.setattr(landmarks, "predict", lambda m, i: (fake(m, i)[0], conf))
        assert np.allclose(landmarks.predict_any_rotation(None, img)[0], [[500, 100]])
