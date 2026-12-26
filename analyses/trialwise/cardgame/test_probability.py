"""Synthetic checks for pre-draw histories and signed rank comparisons."""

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
from probability_history import accumulate, compare_ranks  # noqa: E402
from probability_ranks import counts  # noqa: E402
from probability_transfer import axes, ranks  # noqa: E402


def test_history_precedes_feedback_and_carries_between_runs():
    d = pd.DataFrame(
        dict(
            deck=[1, 1, 2, 1],
            outcome=list("DKDD"),
            run=[1, 1, 1, 2],
            trial=[1, 2, 3, 1],
            exposure=[0, 1, 0, 2],
            p_prior=[0.25, 0.2, 0.25, 2 / 6],
            shift_pp=0.0,
        )
    )
    a = accumulate(d)
    np.testing.assert_allclose(a.P, [0.4, 0.3, 0.3, 0.4])
    np.testing.assert_allclose(a.E, [0.25, 0, 0.25, 0.5])
    np.testing.assert_allclose(a.Q, d.p_prior)
    np.testing.assert_array_equal(a.C, [0, 0, 0, 1])
    with pytest.raises(ValueError, match="Trial order"):
        accumulate(d.iloc[[1, 0, 2, 3]])


def test_ranks_are_within_deck_and_exclude_target_ties():
    d = pd.DataFrame(
        dict(
            deck=[1, 1, 1, 1, 2],
            P=[0.4, 0.3, 0.2, 0.2, 0.1],
            Q=[0.4, 0.1, 0.4, 0.2, 0.5],
        )
    )
    idx = compare_ranks(d, "Q")
    # The audit counts experience ties (zero); neither scoring subset uses them.
    np.testing.assert_array_equal(
        idx, [[0, 0, 0, 1, 1], [1, 2, 3, 2, 3], [1, 1, 1, 1, 1], [1, 0, 1, -1, -1]]
    )
    x = np.array([2.0, 1.0, 1.0, 3.0, 4.0])
    # One tied prediction counts as half a win, not as a dropped pair.
    a = counts(np.column_stack([x, -x]), idx)
    np.testing.assert_array_equal(a, [[2, 0, 0], [2, 1, -1]])
    b = ranks(d, "Q", {"VS": x})
    assert [(r["case"], r["n"], r["total"]) for r in b] == [
        ("opposed", 2, 1),
        ("agree", 2, 0),
    ]


def test_unique_probability_adjusts_labels_and_readout():
    n = 40
    rng = np.random.default_rng(17)
    d = pd.DataFrame(
        dict(
            deck=1,
            outcome=list("DKXZ") * 10,
            P=[0.4, 0.3, 0.2, 0.1] * 10,
            Q=rng.random(n),
            E=rng.random(n),
            U=rng.random(n),
        )
    )
    names, (labels, project) = axes(d, np.eye(n) - np.ones((n, n)) / n)
    np.testing.assert_allclose(np.linalg.norm(labels, axis=0), 1)
    for k in ("Q", "E"):
        j = names.index(k + "_given_PU")
        np.testing.assert_allclose(project[j] @ d[["P", "U"]], 0, atol=1e-10)
        diff = project[j] @ (d[k] - d.P)
        np.testing.assert_allclose(
            labels[:, j], diff / np.linalg.norm(diff), atol=1e-10
        )
        cells = pd.get_dummies(d.outcome).to_numpy(float)
        np.testing.assert_allclose(
            cells.T @ labels[:, names.index(k + "_cell")], 0, atol=1e-10
        )
