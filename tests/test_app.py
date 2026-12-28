import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest
import torch

from boneage import analyse as A
from boneage.app import make_server
from boneage.bones import GUIDE_POINTS, KEYS
from boneage.landmarks import LandmarkNet
from boneage.model import WholeHandNet
from boneage.perbone import PerBoneNet


@pytest.fixture(scope="module")
def analyser(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    torch.save(LandmarkNet(False).state_dict(), d / "l.pt")
    for n, net in (("p", PerBoneNet(True, "efficientnet_b0")), ("w", WholeHandNet(False))):
        (d / n).mkdir()
        torch.save({"model": net.state_dict(), "backbone": "efficientnet_b0"}, d / n / "best.pt")
    (d / "p" / "explanations.json").write_text('{"interval": {"factor": 1.5}}')
    return A.Analyser(d / "l.pt", d / "p", [d / "w"])


def film():
    return np.random.default_rng(0).integers(0, 255, (640, 640), np.uint8)


def fake_points(conf):
    p = np.array([[GUIDE_POINTS[k] for k in KEYS]])
    return lambda m, imgs: (np.repeat(p, len(imgs), 0), np.repeat(np.array([conf]), len(imgs), 0))


def test_explanation_adds_up(analyser, monkeypatch):
    conf = np.full(13, .99)
    conf[4] = .3
    monkeypatch.setattr(A, "predict", fake_points(conf))
    monkeypatch.setattr(A, "predict_any_rotation", lambda m, i: (np.array([GUIDE_POINTS[k] for k in KEYS]), conf))
    r = analyser(film(), True)
    b = r["bones"]
    assert abs(sum(x["weight"] for x in b) - 1) < 1e-4 and abs(sum(x["effect_months"] for x in b)) < 1e-2
    assert abs(sum(x["weight"] * x["age_months"] for x in b if x["found"]) - r["age_months"]) < 1e-2
    assert b[4]["age_months"] is None and b[4]["weight"] == 0 and any("Metacarpal 3" in w or "Metacarpal 5" in w for w in r["warnings"])
    assert r["range_months"][0] < r["age_months"] < r["range_months"][1]


def test_no_age_is_given_when_the_hand_is_not_found(analyser, monkeypatch):
    monkeypatch.setattr(A, "predict", fake_points(np.full(13, .1)))
    monkeypatch.setattr(A, "predict_any_rotation", lambda m, i: (np.zeros((13, 2)), np.full(13, .1)))
    r = analyser(film(), False)
    assert r["age_months"] is None and r["warnings"]


def test_server(analyser):
    s = make_server(lambda f, male: {"shape": f.shape, "male": male}, 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()

    def post(body, sex="male", kind="application/octet-stream"):
        q = urllib.request.Request(f"http://127.0.0.1:{s.server_port}/api/analyse?sex={sex}", body, {"Content-Type": kind})
        try:
            r = urllib.request.urlopen(q)
        except urllib.error.HTTPError as e:
            r = e
        return r.status, json.loads(r.read())
    good = cv2.imencode(".png", film())[1].tobytes()
    assert post(good) == (200, {"shape": [640, 640], "male": True})
    assert post(b"not an image")[0] == 400
    assert post(good, sex="auto") == (200, {"shape": [640, 640], "male": None})
    assert post(good, sex="x")[0] == 404 and post(good, kind="text/plain")[0] == 404
    assert post(bytes(41 << 20))[0] == 413
    s.shutdown()


def test_heat_map_covers_only_found_bones_and_leaves_the_result_alone(analyser, monkeypatch):
    conf = np.full(13, .99)
    conf[KEYS.index("dp1")] = .3  # thumb tip, far from the other bones
    monkeypatch.setattr(A, "predict", fake_points(conf))
    monkeypatch.setattr(A, "predict_any_rotation", lambda m, i: (np.array([GUIDE_POINTS[k] for k in KEYS]), conf))
    shown = {}
    real = A.pictures
    monkeypatch.setattr(A, "pictures", lambda *a: shown.setdefault("p", real(*a)))
    r = analyser(film(), True)
    alpha = shown["p"][0][..., 3]
    x, y = (int(v) for v in GUIDE_POINTS["dp1"])
    assert alpha.shape == (640, 640) and alpha.max() > 0
    assert alpha[y - 5:y + 6, x + 25:x + 36].max() == 0 and alpha[:40, :40].max() == 0
    assert r["bones"][KEYS.index("dp1")]["heat"] is None and r["heat"].startswith("data:image/png")
    monkeypatch.setattr(A, "heat", lambda *a: np.zeros((13, 10, 10), np.float32))
    assert analyser(film(), True)["age_months"] == r["age_months"]


def test_sex_from_the_xray(analyser, monkeypatch):
    conf = np.full(13, .99)
    monkeypatch.setattr(A, "predict", fake_points(conf))
    with pytest.raises(ValueError):
        analyser(film())  # no boy-or-girl model installed
    monkeypatch.setattr(analyser, "sex_nets", [lambda x: torch.tensor([z])], raising=False)
    monkeypatch.setattr(analyser, "sex_rule", {"temperature": 1.0, "sure_from": .95})
    z = 4.0
    girl, boy, auto = analyser(film(), False), analyser(film(), True), analyser(film())
    assert auto["sex"]["male"] and auto["sex"]["sure"] and auto["main_months"] == boy["main_months"]
    assert auto["sex"]["other_months"] == pytest.approx(girl["main_months"])
    z = -1.0
    auto = analyser(film())
    assert not auto["sex"]["male"] and not auto["sex"]["sure"] and auto["age_months"] == girl["age_months"]
    assert auto["sex"]["confidence"] == pytest.approx(1 / (1 + np.exp(-1)))
    # A choice made by the user always wins.
    assert analyser(film(), True)["sex"] == {"from_xray": False, "male": True, "other_months": girl["main_months"]}
