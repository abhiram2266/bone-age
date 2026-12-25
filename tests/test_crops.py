import cv2
import numpy as np

from boneage.bones import GUIDE_POINTS, KEYS
from boneage.crops import cut, to_raw, transforms
from boneage.preprocess import normalise

P = np.array([GUIDE_POINTS[k] for k in KEYS], float)


def test_coordinates_survive_the_round_trip():
    film = np.zeros((1700, 1300), np.uint8)
    film[:] = np.linspace(0, 60, 1300, dtype=np.uint8)
    cv2.circle(film, (900, 400), 100, 255, -1)
    small = normalise(film)
    ys, xs = np.where(small > 200)
    assert np.abs(to_raw([[xs.mean(), ys.mean()]], film.shape)[0] - [900, 400]).max() < 3


def test_crops_ignore_rotation_mirroring_and_scale():
    base = transforms(P)
    probe = P + [6.0, -4.0]
    a = np.deg2rad(35)
    for m in (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * 1.7, np.diag([-1.0, 1.0])):
        for t0, t1, q in zip(base, transforms(P @ m.T + 50), probe):
            assert np.allclose(t0[:, :2] @ q + t0[:, 2], t1[:, :2] @ (m @ q + 50) + t1[:, 2])


def test_each_crop_is_centred_on_its_bone():
    film = np.zeros((640, 640), np.uint8)
    for x, y in P:
        cv2.circle(film, (round(x), round(y)), 3, 255, -1)
    for c in cut(film, P):
        assert c[72:88, 72:88].max() > 200
