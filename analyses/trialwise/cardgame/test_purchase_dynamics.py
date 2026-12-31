"""Synthetic checks on premium coding, crossover and order generalization."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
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
from purchase_dynamics import measures, generalization, ROIS, resample, switchers  # noqa: E402


def test_constant_price_policy_is_not_a_preference_switch():
    # If people always buy the cheaper offer, different offer counts can mimic a switch.
    c = np.tile([1, 1, 2, 2], 27)
    c[:54] = np.tile([1, 2, 2], 18)
    c[54:] = np.tile([1, 1, 2], 18)
    d, _, _ = measures(c, np.zeros(len(c)))
    assert d["raw_cross"] == 1 and d["cross"] == 0
    assert d["late"] == d["early"] == 0.5
    assert abs(d["slope"]) < 1e-10


def test_information_change_direction():
    c = np.tile([1, 2], 54)
    e = np.r_[c[:54] == 1, c[54:] == 2].astype(float)
    d, w, v = measures(c, e)
    assert d["early"] == 0 and d["late"] == 1
    assert d["cross"] == 1 and d["reverse"] == 0
    assert d["slope"] == pytest.approx((d["info_premium"] - d["point_premium"]) / 2)
    assert d["slope"] > 0 and w @ v == pytest.approx(d["slope"])
    opposite, _, _ = measures(c, 1 - e)
    assert opposite["reverse"] == 1
    assert opposite["slope"] == pytest.approx(-d["slope"])
    with pytest.raises(ValueError):
        measures(c[:-1], e[:-1])


def test_movement_without_crossing():
    c = np.tile([1, 2], 54)
    e = (c == 1).astype(float)
    e[55::6] = 1
    d, _, _ = measures(c, e)
    assert d["change"] > 0 and d["late"] < 0.5 and d["cross"] == 0
    assert d["info_premium"] > 0 and abs(d["point_premium"]) < 1e-10


def test_hold_out_order():
    rng = np.random.default_rng(233)
    g = np.arange(19) < 8
    x = pd.DataFrame({r + "_U": rng.normal(size=len(g)) for r in ROIS})
    y = 2 * x.AH_U.to_numpy() - 0.1
    out = list(generalization(x, g, y, resample(g, 99)))
    ah = next(v for v in out if v["region"] == "AH")
    assert ah["cross_order_gain"] == pytest.approx(1)
    assert ah["p_gain"] == pytest.approx(0.01)


def test_exact_switchers_condition_on_eligibility_and_order():
    early = [0.25, 0.4, 0.5, 0.7, 0.1, 0.2, 0.3]
    y = [0, 1, 0, 0, 0, 0, 1]
    d = pd.DataFrame(dict(early=early, raw_early=early, cross=y, raw_cross=y))
    b = pd.DataFrame({r + "_U": y for r in ROIS})
    b["ict_first"] = np.arange(len(y)) >= 4
    for row in switchers(d, b):
        assert row["n"] == 5 and row["switches"] == 2
        assert row["assignments"] == 6
        assert row["r"] == pytest.approx(1.0)
        assert row["p"] == row["max4"] == pytest.approx(1 / 6)
