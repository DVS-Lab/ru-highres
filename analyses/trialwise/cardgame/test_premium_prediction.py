"""Synthetic checks on held-person predictions and selection within folds."""

import sys
from pathlib import Path

import numpy as np
import pytest

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent,
        here.parent / "pass2",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]
from premium_prediction import (  # noqa: E402
    press,
    nested_errors,
    evaluate,
    resample,
    timing_measures,
)


def test_temporal_contrasts_control_premium_condition():
    c = np.tile([1, 2], 54)
    e = (c == 1).astype(float)
    r = timing_measures(c, e)
    assert r["early54"] == r["late54"] == r["full"] == 1
    assert abs(r["linear_decline"]) < 1e-10
    e[54:] = 1 - e[54:]
    r = timing_measures(c, e)
    assert r["early_minus_late"] == 2 and r["linear_decline"] > 0
    assert r["full"] == 0
    with pytest.raises(ValueError, match="Empty premium"):
        timing_measures(np.sort(c), e)


def test_folds_match_direct_refits():
    rng = np.random.default_rng(9117)
    g = np.arange(19) < 8
    x = rng.normal(size=(len(g), 6)) + g[:, None]
    y = rng.normal(size=(4, len(g))) + g
    errors, selected = nested_errors(y, g, x)
    z = np.column_stack([np.ones(len(g)), g])
    for i in range(len(g)):
        train = np.arange(len(g)) != i

        def predict(v):
            d = np.column_stack([z, v])
            return d[i] @ np.linalg.lstsq(d[train], y[:, train].T, rcond=None)[0]

        direct = np.stack([predict(v) for v in x.T])
        slopes = []
        for v in x.T:
            d = np.column_stack([z[train], v[train]])
            slopes.append(np.linalg.lstsq(d, y[:, train].T, rcond=None)[1])
        best = np.argmin(slopes, axis=0)
        np.testing.assert_array_equal(selected[:, i], best)
        np.testing.assert_allclose(
            errors[:, i], y[:, i] - direct[best, np.arange(len(y))]
        )
        np.testing.assert_allclose(y @ press(g, x[:, 0])[i], y[:, i] - direct[0])


def test_no_test_label_leakage():
    rng = np.random.default_rng(318)
    g = np.arange(19) < 11
    x = rng.normal(size=(19, 5))
    y = rng.normal(size=19)
    altered = y.copy()
    altered[0] += 25
    err, best = nested_errors(np.vstack([y, altered]), g, x)
    assert best[0, 0] == best[1, 0]
    assert err[1, 0] - err[0, 0] == pytest.approx(25)
    with pytest.raises(ValueError, match="Dependent"):
        press(g, g)


def test_sign_gain_and_null():
    rng = np.random.default_rng(403)
    g = np.arange(19) < 8
    x = rng.normal(size=len(g))
    y = g - x + rng.normal(size=len(g)) * 0.12
    sampled = y[resample(g, 999)]
    r = evaluate(y, g, x, sampled)
    assert r["slope"] < 0 and r["gain"] > 0.9 and r["p_gain"] < 0.01
    other = evaluate(-y, g, x, -sampled)
    assert other["slope"] == pytest.approx(-r["slope"])
    assert other["p_gain"] == r["p_gain"]
