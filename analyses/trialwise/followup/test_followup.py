"""Synthetic checks for signed templates, inference and adjusted designs."""

import sys
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent,
        here.parent / "pass2",
        here.parent / "cardgame",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]

from cohorts import exact  # noqa: E402
from injection import model_curve, operating  # noqa: E402
from money_audit import reconstruct  # noqa: E402
from money_timing import audit  # noqa: E402
from ordered_choice import choice, correspondence, weights  # noqa: E402
from regional_slopes import slopes, controls, ICT  # noqa: E402


def test_flip():
    for x in (np.array([0.13, -0.21, 0.15, -0.7, 0.1]), np.arange(-3, 4)):
        direct = np.array(list(product([-1, 1], repeat=len(x)))) @ x
        assert exact(x) == np.mean(abs(direct) >= abs(x.sum()) - 1e-12)


def test_h4_sign_and_sampling():
    a = np.eye(4)
    np.testing.assert_allclose(correspondence(a, a[::-1]), 4 / 3)
    np.testing.assert_allclose(correspondence(a, a), -4 / 3)
    codes = np.repeat(np.arange(1, 5), [3, 4, 5, 6])
    w = weights(codes, 2, np.random.default_rng(11))
    np.testing.assert_allclose(w.sum(-1), 1)
    assert np.all((w[1:] > 0).sum(-1) == 2)
    np.testing.assert_allclose(w @ codes, np.broadcast_to([1, 2, 3, 4], w.shape[:2]))


def test_adjacent():
    d = pd.DataFrame(
        dict(trial=[1, 3, 4, 5], deck=[2, 2, 1, 1], stay_next=[np.nan, 0, 1, np.nan])
    )
    result = choice(d)
    assert result.trial.tolist() == [3, 4]
    assert result.stay.tolist() == [0, 1]


def test_adjusted_effect_scale():
    rng = np.random.default_rng(9)
    n = 40
    d = pd.DataFrame(
        dict(
            trial=np.arange(1, n + 1),
            rt=rng.random(n),
            exposure=np.arange(n),
            deck=rng.integers(1, 4, n),
            outcome=list("DKXZ") * 10,
        )
    )
    z = controls(d, ICT)
    np.testing.assert_allclose(z.T @ z, np.eye(z.shape[1]), atol=1e-12)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    fb = rng.standard_normal((300, n))
    extra = rng.standard_normal((300, 6))
    v = rng.standard_normal(n) + 3 * z[:, 1]
    trial = 0.7 * (v - v.mean()) / v.std() + 1.2 + 25 * z[:, 1]
    y = fb @ trial + extra[:, 0] + rng.normal(0, 1e-5, 300)
    value = slopes(fb, extra, z, y, trial, v)
    np.testing.assert_allclose([value["ar"], value["film"]], 0.7, atol=1e-5)
    assert value["vif"] >= 1


def test_card_values_and_intervals():
    np.testing.assert_array_equal(
        reconstruct(np.array([1, 0, 1, 0]), np.array([6, 1, 3, 5])), [3, 3, 1, 2]
    )
    n = 45
    isi = np.repeat(3 + np.arange(5) * 1.5, [23, 12, 6, 3, 1])
    iti = np.repeat(4 + np.arange(5) * 1.75, [23, 12, 6, 3, 1])
    decision = np.r_[0, np.cumsum(iti + isi + 2.25)[:-1]]
    result = audit(
        pd.DataFrame(
            dict(
                ITI=iti,
                ISI=isi,
                lapse=np.zeros(n),
                outcome=2,
                decisionphase_onset=decision,
                feedback_onset=decision + 1.5 + isi,
            )
        )
    )
    assert result["median_duration"] == 0.75 and result["max_gap"] == 0


def test_injection_and_positive_tail():
    g = np.eye(16)[None]
    y = model_curve(g, np.zeros((1, 16, 9)))[:, 0]
    np.testing.assert_allclose(y[:2], 0, atol=1e-10)
    assert (np.diff(y[2:]) > 0).all()
    x = -np.ones((100, 19))
    assert operating(x)["positive"] == 0 and operating(x)["two_sided"] == 1
