"""Synthetic checks for pre-draw forecasting, person folds and timing controls."""

import numpy as np
import pytest

from bonus_value import expected_gain
from deck_data import DISTRIBUTION, jackknife
from deck_learning import trajectories, moderation
from deck_models import predict_gain, reset_forecast
from deck_replay import gain
from deck_strategy import histories
from deck_timing import nuisance
from feedback import annotate
from transfer import ICT, targets_for
from information_levels import add_frequency
from bonus_value import bonus_values


def synthetic():
    rng = np.random.default_rng(73)
    runs = [
        [
            dict(
                deck=int(rng.integers(1, 3)),
                outcome=rng.choice(list("DKXZ")),
                trial=i + 1,
                run=j,
                rt=rng.random(),
                fd=rng.random(),
            )
            for i in range(40)
        ]
        for j in (1, 2)
    ]
    rows = annotate(runs, ICT)
    return add_frequency(rows.join(bonus_values(rows)))


def test_choice_no_current_or_future_outcome():
    rows = synthetic()
    f, (x, y) = trajectories(rows, ICT)
    h, v = histories(rows, ICT)
    alt = rows.copy()
    alt.loc[len(alt) - 1, "outcome"] = "X" if alt.outcome.iloc[-1] != "X" else "K"
    j = alt.index[-1]
    prev = rows.iloc[:-1]
    prev = prev[prev.deck == alt.deck[j]]
    alt.loc[j, "p_prior"] = (1 + (prev.outcome == alt.outcome[j]).sum()) / (
        4 + len(prev)
    )
    # The probability of the observed outcome changes, but value computed before choice cannot.
    f1, (x1, y1) = trajectories(alt, ICT)
    h1, v1 = histories(alt, ICT)
    for a, b in ((f, f1), (x, x1), (y, y1), (h, h1), (v, v1)):
        np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(v[:40], x[:40, :, -1])
    assert reset_forecast(rows.iloc[40:])[0] == 0.25
    np.testing.assert_allclose(reset_forecast(rows.iloc[:40]), rows.p_prior[:40])
    np.testing.assert_allclose(DISTRIBUTION.sum(1), 1)
    assert f[0] == pytest.approx(-0.05)


def test_vectorized_integral_matches_original():
    rng = np.random.default_rng(21)
    counts = rng.integers(1, 20, (3, 6, 3, 4))
    counts[0, 0] = 1
    ref = np.stack([expected_gain(c) for c in counts.reshape(-1, 3, 4)])
    np.testing.assert_allclose(gain(counts).reshape(-1, 3), ref, atol=1e-10)


def test_group_gram_and_held_out_scale():
    rng = np.random.default_rng(11)
    z = rng.normal(size=(15, 2, 20, 4))
    z[:, :, :, 3] = z[:, :, :, 1] * 0.4 + rng.normal(size=(15, 2, 20)) * 0.1

    def solve(data):
        return predict_gain((data.swapaxes(-2, -1) @ data).mean(axis=1), [0, 1])

    score, energy, coef = solve(z)
    x = z[1:, :, :, :2].reshape(-1, 2)
    y = z[1:, :, :, 3].ravel()
    w = np.linalg.solve(x.T @ x + np.eye(2) * 0.01 * 28, x.T @ y)
    np.testing.assert_allclose(w, coef[0])
    assert score[0] == pytest.approx(
        energy[0] - np.sum((z[0, :, :, :2] @ w - z[0, :, :, 3]) ** 2) / 2
    )
    z[0, :, :, 3] *= -3
    np.testing.assert_allclose(solve(z)[2][0], coef[0])
    assert score.mean() > 0


def test_two_deck_timing_and_fidelity():
    rows = synthetic().iloc[:40].copy()
    f, _ = trajectories(rows, ICT)
    (_, proj), _ = targets_for(rows, ICT)
    for name in ("time", "rt", "fd"):
        target, q = nuisance(rows, ICT, name)
        np.testing.assert_allclose(q[0] @ target, target, atol=1e-9)
        assert np.linalg.norm(target) == pytest.approx(1.0)
    y = (rows.programmed.to_numpy() - 0.25) * (f - f.mean())
    result = moderation(rows, f, proj[0], y)
    assert result["base_fidelity"] == pytest.approx(1.0)
    assert result["cell_fidelity"] == pytest.approx(1.0)


def test_jackknife_matches_mean_se():
    data = np.random.default_rng(51).normal(size=17)
    stats = jackknife(np.r_[data.mean(), (data.sum() - data) / 16])
    assert stats["se"] == pytest.approx(data.std(ddof=1) / np.sqrt(len(data)))
