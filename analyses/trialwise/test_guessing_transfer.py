"""Synthetic checks for the independent affective-reward pilot."""

import numpy as np
import pandas as pd
import pytest

from guessing_transfer import associations, evaluate, guessing_trials, training_target


def log():
    t = np.arange(45)
    rows = pd.DataFrame(
        dict(
            decisionphase_onset=t * 10.0,
            feedback_onset=t * 10.0 + 2,
            RT=np.random.default_rng(8).uniform(0.2, 1.5, len(t)),
            ishigh=t % 2,
            cardvalue=np.resize([1, 8, 5, 2, 9, 5], len(t)),
            outcome=np.resize([3, 3, 2, 1, 1, 2], len(t)),
            lapse=(t == 1).astype(int),
        )
    )
    labels = pd.DataFrame(
        dict(
            label=np.resize(
                ["gain", "gain", "neutral", "loss", "loss", "neutral"], len(t)
            ),
            onset=rows.feedback_onset.copy(),
        )
    )
    labels.loc[1] = ["lapse", 10]
    return rows, labels


def test_valence_alignment():
    rows, labels = log()
    g = guessing_trials(rows, labels)
    assert g.trial.tolist()[:5] == [1, 4, 5, 7, 8]
    y, _ = training_target(g)
    np.testing.assert_allclose(y.T @ g[["RT", "ishigh"]].values, 0, atol=1e-10)
    with pytest.raises(ValueError, match="coding"):
        guessing_trials(rows.assign(outcome=1), labels)
    with pytest.raises(ValueError, match="order"):
        guessing_trials(rows, labels.iloc[::-1])
    with pytest.raises(AssertionError):
        guessing_trials(rows, labels.assign(onset=labels.onset + 1))


def test_pattern_transfer_and_opposed_means():
    rng = np.random.default_rng(44)
    g = guessing_trials(*log())
    y = (g.outcome.to_numpy() - 2)[:, None]
    pattern = np.array([1, -1, 1, -1])
    train = [y * (pattern + 2), y * (pattern - 2)]
    tests = {}
    for task in ("affective", "informative"):
        for run in (1, 2):
            events = pd.DataFrame(
                dict(
                    trial=np.arange(40) + 1,
                    rt=rng.random(40),
                    deck=rng.integers(1, 4, 40),
                    exposure=rng.integers(0, 10, 40),
                    fd=rng.random(40),
                    outcome=rng.choice(list("DKXZ"), 40),
                    points=rng.normal(size=40),
                    shift_pp=rng.normal(size=40),
                )
            )
            values = events.points if task == "affective" else -events.shift_pp
            tests[task, run] = (values.to_numpy()[:, None] * (pattern + 1), events)
    scores = evaluate(train, [g, g], tests, pattern=True)
    assert scores["held_out_auc"] == pytest.approx(1)
    assert scores["gain_map_r"] == pytest.approx(1)
    opposite = evaluate([train[0], -train[1]], [g, g], tests, pattern=True)
    assert opposite["gain_map_r"] == pytest.approx(-1)
    assert scores["points_minus_shift"] == pytest.approx(2)
    mean = evaluate(train, [g, g], tests, pattern=False)
    assert mean["opposed_signs"] == 1
    assert mean["held_out_auc"] == pytest.approx(0)
    assert mean["points_minus_shift"] == pytest.approx(0)
    assert mean["response_points"] == pytest.approx(1)
    assert mean["response_shift_pp"] == pytest.approx(-1)


def test_paired_associations():
    rng = np.random.default_rng(9)
    x = rng.normal(size=16)
    v = rng.normal(size=16)
    g = pd.DataFrame(
        dict(
            subject=range(len(x)),
            gain_response=x,
            response_points=v,
            response_shift_pp=v,
            response_programmed=-x,
        )
    )
    a = associations(g, draws=500).set_index("metric")
    assert a.loc["programmed", "estimate"] == pytest.approx(-1)
    np.testing.assert_allclose(
        a.loc["points_minus_shift", ["estimate", "low", "high", "loo_min", "loo_max"]],
        0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="pairs"):
        associations(g.assign(subject=1))
