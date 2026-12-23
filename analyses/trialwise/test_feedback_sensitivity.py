"""Synthetic checks for precision matching and learned vs. static targets."""

import numpy as np
import pandas as pd
import pytest

from cross_task import ACT, ICT, labels, score_ids
from feedback_sensitivity import adjusted_targets, balance, draws, transfer, trend, trial_slope
from information_levels import add_frequency
from regional import contrasts


def test_draws_without_replacement():
    a = np.repeat([1, 2, 3, 4], [6, 3, 5, 7])
    idx = draws(a, 3, 400, np.random.default_rng(4))
    assert idx.shape == (400, 4, 3)
    assert (a[idx] == np.arange(1, 5)[None, :, None]).all()
    assert (np.diff(np.sort(idx, axis=-1), axis=-1) > 0).all()
    with pytest.raises(ValueError, match="undersized"):
        draws(a, 4, 20, np.random.default_rng(4))


def test_trial_slope_matches_all_pairs_with_unequal_counts():
    rng = np.random.default_rng(97)
    a, b = np.tile([1, 2, 3, 4], 2), np.repeat([1, 2, 3, 4], [2, 4, 7, 15])
    x, y = rng.normal(size=(len(a), 30)), rng.normal(size=(len(b), 30))
    r = np.corrcoef(x, y)[: len(a), len(a) :]
    by_level = [r[a == v][:, b == v].mean() for v in range(1, 5)]
    expected = np.polyfit(np.arange(1, 5), by_level, 1)[0]
    assert trial_slope([x, y], [a, b]) == pytest.approx(expected)
    # Replicating a level's observations cannot give that level greater weight.
    idx = np.r_[np.arange(len(b)), np.flatnonzero(b == 2)]
    assert trial_slope([x, y[idx]], [a, b[idx]]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="nonempty"):
        trial_slope([x, y[b != 1]], [a, b[b != 1]])


def test_balanced_design_unchanged_and_matches_original():
    rng = np.random.default_rng(362)
    levels = {(t, i): np.repeat(np.arange(1, 5), 3) for t in [ACT, ICT] for i in [1, 2]}
    x = {k: rng.normal(size=(12, 50)) for k in levels}
    results = balance(x, {"ventral": np.ones(50, bool)}, levels, 100, rng)[0]
    full = contrasts(
        *[np.stack([x[t, i].reshape(4, 3, 50).mean(axis=1) for i in [1, 2]]) for t in [ACT, ICT]]
    )
    for k in [ACT, ICT, "difference"]:
        assert results["balanced_" + k] == pytest.approx(full["diagonal_trend_" + k])
    assert abs(results["contrast_change"]) < 1e-10
    with pytest.raises(ValueError, match="Undefined"):
        trend(np.ones((4, 5)), np.ones((4, 5)))


def example():
    rng = np.random.default_rng(85)
    events = {}
    for t in (ACT, ICT):
        for i in (1, 2):
            n = 36 + i
            events[t, i] = pd.DataFrame(
                dict(
                    points=rng.integers(1, 5, n),
                    trial=np.arange(n) + 1,
                    deck=rng.integers(1, 4, n),
                    outcome=rng.choice(list("DKXZ"), n),
                    scan=i * 2 - (t == ACT),
                    p_prior=rng.random(n),
                    shift_pp=rng.random(n),
                    exposure=rng.integers(0, 12, n),
                    rt=rng.random(n),
                    fd=rng.random(n),
                )
            )
    return events


def test_cell_removes_static_pairs_and_preserves_within_cell():
    rows = example()[ICT, 1]
    unit, p, retained = adjusted_targets(rows, ICT, True)
    assert set(retained) == {"p_prior", "shift_pp"} and unit.shape == (37, 2)
    np.testing.assert_allclose(p[0] @ add_frequency(rows).programmed, 0, atol=1e-10)
    offset = rows.deck * rows.outcome.map(dict(D=3, K=1, X=0, Z=4))
    shifted = rows.assign(p_prior=rows.p_prior + offset, shift_pp=rows.shift_pp - offset)
    np.testing.assert_allclose(adjusted_targets(shifted, ICT, True)[0], unit, atol=1e-9)
    with pytest.raises(ValueError, match="Insufficient"):
        adjusted_targets(rows.assign(p_prior=offset), ICT, True)


def test_extended_predictors_preserve_both_transfer_directions():
    events = example()
    rng = np.random.default_rng(51)
    mask = np.ones(50, bool)
    arrays = {key: rng.normal(size=(len(v), 50)) for key, v in events.items()}
    original = score_ids(
        {k: x.T for k, x in arrays.items()},
        {k: labels(v, k[0]) for k, v in events.items()},
        np.arange(50)[None],
    )[0]
    values, _ = transfer(arrays, {"ventral": mask}, events, False)
    for i, task in enumerate([ACT, ICT]):
        assert values[i]["train"] == task
        np.testing.assert_allclose(
            [values[i]["programmed"], values[i]["shift_pp"]], original[i, :, :, 0].mean(axis=0)
        )
    within, _ = transfer(arrays, {"ventral": mask}, events, True)
    assert "programmed" not in within[-1]
    assert within[-1]["p_prior"] == pytest.approx((within[0]["p_prior"] + within[1]["p_prior"]) / 2)
