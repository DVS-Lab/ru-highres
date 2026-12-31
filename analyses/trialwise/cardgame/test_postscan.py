"""Synthetic scoring and independent validation of participant-level prediction."""

from pathlib import Path
import sys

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
from postscan import joint, score, resample, policy_ceilings  # noqa: E402


def test_policy_can_use_ordered_decks_without_letters():
    key = pd.DataFrame(
        dict(
            left_deck=[1, 2] * 6, right_deck=[2, 1] * 6, correct_deck=[1] * 10 + [2] * 2
        )
    )
    assert policy_ceilings(key) == pytest.approx((0.5, 10 / 12))
    key.loc[0, "correct_deck"] = 3
    with pytest.raises(ValueError, match="quiz key"):
        policy_ceilings(key)


def test_premium_sign_and_validation():
    records = [
        dict(condition=c, exchange=int(c == 1), price=3, RT=1.0)
        for _ in range(54)
        for c in [1, 2]
    ]
    a = [1] * 8 + [0] * 4
    r = score(a, a, records)
    assert r["wtp"] == 1
    assert r["quiz"] == pytest.approx(2 / 3)
    assert r["easy_minus_hard"] == 1
    for row in records:
        row["condition"] = 3 - row["condition"]
    assert score(a, a, records)["wtp"] == -1
    with pytest.raises(ValueError, match="Quiz"):
        score(a, a[:-1], records)
    with pytest.raises(ValueError, match="WTP"):
        score(a, a, records[:-1])
    records[0]["price"] = 1
    with pytest.raises(ValueError, match="WTP"):
        score(a, a, records)


def test_joint_against_direct_refits():
    rng = np.random.default_rng(4123)
    g = np.arange(19) < 8
    x = rng.normal(size=(len(g), 2))
    x[:, 1] += g
    y = g - 0.7 * x[:, 0] + 0.3 * x[:, 1] + rng.normal(size=len(g)) * 0.3
    perm = resample(g, 999)
    assert (g[perm] == g).all()
    r = joint(y, g, x, perm, resample(g, 200, True))
    assert r["quiz"] < 0 < r["wtp"]
    assert r["perm_p"] < 0.01

    def rmse(z):
        errors = []
        for i in range(len(g)):
            k = np.arange(len(g)) != i
            b = np.linalg.lstsq(z[k], y[k], rcond=None)[0]
            errors.append(y[i] - z[i] @ b)
        return np.sqrt(np.mean(np.square(errors)))

    order = np.column_stack([np.ones(len(g)), g])
    assert r["loo_order_rmse"] == pytest.approx(rmse(order))
    assert r["loo_joint_rmse"] == pytest.approx(rmse(np.column_stack([order, x])))
    assert r["added_r2"] == pytest.approx(r["total_r2"] - r["order_r2"])
    assert r["reduction"] == pytest.approx(r["original"] - r["adjusted"])
