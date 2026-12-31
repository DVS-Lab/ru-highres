"""Synthetic checks of control attribution, spatial support and quiz alignment."""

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
        here.parent / "cardvalue",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]

from hippocampal_history import contributions, measurements, weights  # noqa: E402
from pooling_control import shuffled  # noqa: E402
from quiz_link import TERMS, predictors  # noqa: E402
from spatial_pooling import OFFSETS, WIDTHS, pooling  # noqa: E402


def test_marginal_contributions_allocate_interaction_equally():
    k, e, n, r = ((np.arange(16) >> j) & 1 for j in range(4))
    score = 3 * k - 2 * e + n - 4 * r + 6 * k * n
    np.testing.assert_allclose(
        contributions(np.stack([score, -score])), [[6, -2, 4, -4], [-6, 2, -4, 4]]
    )


def test_boundary_matches_explicit_trial_pooling():
    xyz = np.array([[0, 0, 0], [1.76, 0, 0], [3.52, 0, 0], [5.28, 0, 0]])
    p = np.array([False, False, True, True])
    v = np.random.default_rng(134).normal(size=(25, len(p)))
    iterator = weights(xyz, p)
    _, w, _ = next(iterator)
    assert np.allclose(v @ w.T, np.column_stack([v[:, ~p].mean(1), v[:, p].mean(1)]))
    mixes = []
    for width in WIDTHS:
        for offset in OFFSETS:
            _, w, cross = next(iterator)
            mix = pooling(xyz, width, offset)(v)
            expected = np.column_stack([mix[:, ~p].mean(1), mix[:, p].mean(1)])
            np.testing.assert_allclose(v @ w.T, expected)
            mixes.append(cross.sum())
            for mask in [p, ~p]:
                same = pooling(xyz[mask], width, offset)(v[:, mask])
                np.testing.assert_allclose(same.mean(1), v[:, mask].mean(1))
    assert min(mixes) == 0 and max(mixes) > 0


def test_posterior_minus_anterior_sign():
    raw = np.linspace(-1, 1, 30)
    q = np.eye(30) - np.ones((30, 30)) / 30
    result = measurements(q, raw, np.column_stack([-raw, 2 * raw]))
    assert result["correlation"] == pytest.approx(2)
    assert result["scaled"] == pytest.approx(3 * raw.std(ddof=1))


def test_shuffled_groups_share_assignment_and_occupancy():
    x = np.eye(10)
    op = pooling(np.column_stack([np.arange(10), np.zeros((10, 2))]), 3, 0)
    y = shuffled({"a": x, "b": 2 * x}, [op] * 8, np.random.default_rng(29))
    np.testing.assert_allclose(y["a"] * 2, y["b"])
    for draw in y["a"]:
        np.testing.assert_array_equal((draw > 0).sum(0), (op(x) > 0).sum(0))
        np.testing.assert_allclose(draw.sum(0), 1)
    assert not np.array_equal(y["a"][0], op(x))


def test_behavior_predictors_reorder_by_roster_and_reject_mismatch():
    people = ["b", "a", "c"]
    gradient = pd.DataFrame(
        [
            dict(
                subject=s,
                run=j,
                term=t,
                correlation=i + j,
                difference_signal=i,
                scaled=i,
            )
            for t in TERMS
            for i, s in enumerate(sorted(people))
            for j in (1, 2)
        ]
    )
    scores = pd.DataFrame(
        [
            dict(
                subject=s,
                readout="mean",
                roi=r,
                **{t: 0 if r == "anterior" else i + 1.5 for t in TERMS},
            )
            for i, s in enumerate(sorted(people))
            for r in ("anterior", "posterior")
        ]
    )
    out = list(predictors(gradient, scores, people))
    np.testing.assert_allclose(out[0][2], [2.5, 1.5, 3.5])
    scores.loc[0, "Q_net"] = 1
    with pytest.raises(AssertionError):
        list(predictors(gradient, scores, people))
