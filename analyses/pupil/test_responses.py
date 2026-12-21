"""Synthetic tests for the online observer and pupil models."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import beta

from evidence import bonus_accuracy, score_letters, superiority
from paired import match
from responses import describe, gradients
from combined import evaluate, SOURCES


def test_superiority_and_no_future_leakage():
    a, b, c, d = 4, 12, 3, 5
    expected = quad(lambda v: beta.pdf(v, a, b) * beta.cdf(v, c, d), 0, 1)[0]
    assert superiority(a, b, c, d) == pytest.approx(expected)
    rows = pd.DataFrame({"deck": [1, 1, 2, 3, 2], "outcome": list("DDKXZ")})
    shifts = score_letters(rows)
    assert 0 < shifts[1] < shifts[0]
    np.testing.assert_allclose(shifts[:3], score_letters(rows.iloc[:3]))
    np.testing.assert_allclose(shifts, score_letters(rows.assign(deck=4 - rows.deck)))
    with pytest.raises(ValueError):
        score_letters(rows.assign(outcome="4"))


def test_bonus_key_and_ties():
    # Frequencies from the letter game, in D K X Z order.
    rows = pd.DataFrame(
        [
            (i, c)
            for i, counts in enumerate([[4, 3, 2, 1], [3, 2, 1, 4], [2, 1, 4, 3]], 1)
            for c, n in zip("DKXZ", counts, strict=True)
            for _ in range(n)
        ],
        columns=["deck", "outcome"],
    )
    assert bonus_accuracy(rows.iloc[:0]) == 0.5
    assert bonus_accuracy(rows) == 1


def synthetic():
    rng = np.random.default_rng(7)
    n = 52
    points = rng.integers(1, 5, n)
    trial = np.tile(np.delete(np.arange(1, 28), 3), 2)
    return pd.DataFrame(
        dict(
            person="one",
            task="affective",
            trial=trial,
            run=np.repeat([1, 2], 26),
            deck=rng.integers(1, 4, n),
            points=points,
            outcome=points.astype(str),
            onset=trial * 12.0,
            choice_onset=trial * 12.0 - 4,
            usable=trial != 2,
            exposure=trial,
            pupil=points * 3.0,
            latency=rng.random(n),
            baseline=rng.uniform(3, 5, n),
        )
    )


def test_trial_keys_and_cross_run_folds():
    rows = synthetic()
    events = rows.iloc[::-1].assign(fd=0.1).reset_index(drop=True)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(len(rows), 16))
    grid = {k: np.repeat(np.arange(4) == i, 4) for i, k in enumerate(SOURCES)}
    report, usable = evaluate(rows, events, x, grid, "points")
    assert usable.trial.tolist() == events.iloc[usable.beta_row].trial.tolist()
    assert [f["n"] for f in report["anterior"]["pattern"]] == [25, 25]
    assert 4 not in set(usable.trial)
    with pytest.raises(ValueError, match="timing"):
        match(rows, events.assign(onset=events.onset + 0.002))
    with pytest.raises(ValueError, match="identity"):
        match(rows, events.assign(outcome="0"))
    with pytest.raises(ValueError, match="extra"):
        match(rows, events.iloc[1:])
    with pytest.raises(ValueError):
        match(rows, pd.concat([events, events.iloc[:1]]))


def test_equal_weight_people_not_trials():
    a = synthetic()
    b = a[a.run == 1].copy()
    b["person"] = "two"
    b["pupil"] = -b.pupil
    slopes = gradients(pd.concat([a, b], ignore_index=True), "points", "raw_units")
    np.testing.assert_allclose(slopes, [3, -3])
    assert describe(slopes)["mean"] == pytest.approx(0)
