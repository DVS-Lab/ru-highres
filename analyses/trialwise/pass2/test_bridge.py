"""Regression tests for run pairing, timing, histories and target comparisons."""

import numpy as np
import pandas as pd
import pytest

from bridge import paired, scenario_results
from meaning import comparisons, history, normalize, residual_cells
from stationarity import metrics, templates


def test_reverse_uses_physical_pair():
    a = np.arange(12).reshape(2, 2, 3)
    reverse = a.swapaxes(0, 1) + 4
    both = paired(np.vstack([a.reshape(4, 3), reverse.reshape(4, 3)]))
    np.testing.assert_array_equal(both, a + 2)
    first = metrics(0, [0, 1, 2, 3], True)
    second = metrics(0, [0, 1, 2, 3], False)
    assert first["midpoint"] == second["distant"] == 2
    assert first["matched_lag"] == -second["matched_lag"] == -0.5


def test_temporal_models():
    q = np.eye(4)
    for mode in ("fixed", "gradual", "reset"):
        x = np.array(templates(q, mode))
        gram = x @ x.T
        if mode == "gradual":
            np.testing.assert_allclose(
                gram, 0.5 ** np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
            )
        vals = metrics((gram[0, 2] + gram[1, 3]) / 2, gram[::2, 1::2].ravel(), True)
        if mode == "reset":
            assert vals["within"] == 0 and vals["shift"] == 1
            assert vals["gap"] == -0.5
        else:
            assert vals["matched_lag"] == pytest.approx(0, abs=1e-14)
            assert vals["gap"] == pytest.approx(0 if mode == "fixed" else -0.15625)


def test_one_signal_counts_by_group():
    x = np.tile(np.linspace(-1, 1, 19), (3, 1))
    cross = x + np.array([1.0, 0.8, 0.0])[:, None]
    within = np.repeat(x[:, None], 6, axis=1)
    within[1, 0] += 1
    within[0, 1] -= 1
    out = scenario_results(cross, within, 0.9)
    assert out["t_detect"] == 2 and out["as_large"] == 1
    assert out["holm_joint"] == out["raw_large_joint"] == 1


def test_predictive_history_is_pre_draw_and_carried():
    rows = pd.DataFrame(
        dict(
            run=[1, 1, 2],
            trial=[1, 5, 1],
            deck=[1, 2, 1],
            outcome=["D", "D", "D"],
            p_prior=[0.25, 0.25, 0.4],
            exposure=[0, 0, 1],
            change_pp=0.0,
            update_bits=0.0,
        )
    )
    a = history(rows)
    np.testing.assert_allclose(a[:, 2], [0.25, 0.25, 1])
    np.testing.assert_allclose(a[:, 3], [0.0, 0.0, np.exp(-10)])
    assert a[2, 4] == pytest.approx(np.log(0.4 / 0.325))
    rows.loc[2, "p_prior"] = 0.5
    with pytest.raises(ValueError, match="history"):
        history(rows)


def test_cell_projection_removes_static_terms():
    rows = pd.DataFrame(dict(deck=[1, 1, 2, 2] * 6, outcome=["D", "X", "D", "X"] * 6))
    q = np.eye(24) - np.ones((24, 24)) / 24
    filt = residual_cells(q, rows)
    p = np.tile([0.1, 0.2, 0.4, 0.3], 6)
    x = np.arange(24)
    np.testing.assert_allclose(filt @ p, 0, atol=1e-10)
    np.testing.assert_allclose(
        normalize(filt @ (p - x)), normalize(filt @ (-x)), atol=1e-10
    )
    with pytest.raises(ValueError, match="variation"):
        normalize(filt @ p)


def test_paired_difference_uses_subject_covariance():
    rng = np.random.default_rng(321)
    people = [
        {
            (r, f): rng.normal(size=(3, n))
            for r in ("ventral", "anterior")
            for f, n in (("ACT", 4), ("ICT", 11), ("cell", 9))
        }
        for _ in range(19)
    ]
    stats = comparisons(people)
    ref = np.array([v["ventral", "ACT"] - v["anterior", "ACT"] for v in people])
    target = ref[:, 2, 0] - ref[:, 2, 2]
    row = stats.query("train=='both' and right=='ACT_unsigned_RPE'").iloc[0]
    assert row["mean"] == pytest.approx(target.mean())
    assert row.t == pytest.approx(target.mean() / target.std(ddof=1) * np.sqrt(19))
    assert row.holm8 >= row.p
