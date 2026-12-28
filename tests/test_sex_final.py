import numpy as np
import pytest

from boneage.sex_final import fit_temperature, logit, squash, trust


def test_temperature_undoes_overconfidence():
    r = np.random.default_rng(0)
    z = r.normal(0, 2, 40000)
    male = (r.random(len(z)) < squash(z)).astype(int)
    assert fit_temperature(z, male) == pytest.approx(1, abs=0.06)
    assert fit_temperature(z * 2, male) == pytest.approx(2, abs=0.12)


def test_logit_round_trip_and_trust():
    p = np.array([0.99, 0.02, 0.6, 0.97])
    assert np.allclose(squash(logit(p)), p)
    t = trust(p, np.array([1, 0, 0, 0]))
    assert t["sure"]["n"] == 3 and t["sure"]["right"] == pytest.approx(2 / 3) and t["not_sure"]["right"] == 0
