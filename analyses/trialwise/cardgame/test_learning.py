"""Synthetic checks for sequence, label reconstruction and statistical units."""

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

from feedback import annotate  # noqa: E402
from evidence import comparisons  # noqa: E402
from learning_history import history_values, starting  # noqa: E402
from learning_inputs import evidence_by_run, restart, ICT  # noqa: E402
from learning_order import aligned, fit, resample, attenuation, association  # noqa: E402
from learning_pairs import allocations, contrasts, results  # noqa: E402


def test_observer_restart_and_evidence():
    a, b = [
        [
            dict(deck=i % 2 + 1, outcome=c, trial=i * 2 + 1, run=j)
            for i, c in enumerate(seq)
        ]
        for j, seq in enumerate(["DDZKXK", "DKZXXD"], 1)
    ]
    d = annotate([a, b], ICT)
    x = evidence_by_run(d)
    alt = annotate([a, [dict(row, outcome="Z") for row in b]], ICT)
    assert x["evidence1"] == evidence_by_run(alt)["evidence1"]
    z = starting(d.iloc[:6], np.random.default_rng(52), 10)
    np.testing.assert_array_equal(z.sum(-1), np.tile([7, 7, 4], (11, 1)))
    second = d.iloc[6:].reset_index(drop=True)
    q, u = history_values(z, second)
    np.testing.assert_allclose(q[0], second.p_prior)
    for idx, counts in enumerate(z.copy()):
        for t, row in enumerate(second.itertuples()):
            before = comparisons(counts)
            counts[row.deck - 1, "DKXZ".index(row.outcome)] += 1
            assert u[idx, t] == pytest.approx(
                100 * abs(before - comparisons(counts)).mean()
            )
    reset = restart(second)
    q, u = history_values(np.ones((1, 3, 4), int), second)
    np.testing.assert_allclose(q[0], reset.p_prior)
    np.testing.assert_allclose(u[0], reset.shift_pp)
    assert reset.p_prior.iloc[0] == 0.25


def test_order_and_deletion_predictions():
    g = np.arange(19) < 8
    rng = np.random.default_rng(1)
    x = rng.normal(size=len(g)) + g
    y = x + g + rng.normal(size=len(g)) * 0.1
    perm = resample(g, 499)
    np.testing.assert_array_equal(g[perm], np.broadcast_to(g, perm.shape))
    a = association(x, y, g, perm)
    assert a["partial_r"] > 0.95 and a["perm_p"] < 0.01
    z = np.column_stack([np.ones(len(g)), g, x])
    _, _, e, deleted = fit(y, g, x)
    for i in range(len(x)):
        sel = np.arange(len(x)) != i
        b = np.linalg.lstsq(z[sel], y[sel], rcond=None)[0]
        np.testing.assert_allclose(deleted[:, i], b)
        assert e[i] == pytest.approx(y[i] - z[i] @ b)
    stats = attenuation(y, g, x, resample(g, 500, True))
    assert stats["adjusted"] == pytest.approx(np.linalg.lstsq(z, y, rcond=None)[0][1])
    assert stats["reduction"] > 0


def test_physical_pairs_and_alignment():
    g = np.arange(8) < 3
    x = np.random.default_rng(100).normal(size=(8, 4))
    weights = allocations(g)
    assert weights.shape == (56, 8)
    c = contrasts(x)
    np.testing.assert_allclose(
        c["interaction"][:, 2], x[:, 2] - x[:, [0, 1, 3]].mean(1)
    )
    for j, row in enumerate(results(x, g, weights, [{}] * 4)):
        assert row["delta"] == pytest.approx(x[g, j].mean() - x[~g, j].mean())
        assert row["p"] <= row["max_p"]
    z = pd.DataFrame({"Unnamed: 1": ["B", "A"], "value": [2, 1]})
    assert aligned(z, ["A", "B"]).value.tolist() == [1, 2]
    with pytest.raises(ValueError):
        aligned(z, ["A", "C"])
