"""Synthetic fixtures only."""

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

from decode_card import auc, fold, rotate, ridge, signflip  # noqa: E402
from observer_card import adjacent, observer  # noqa: E402
from guessing_transfer import guessing_trials  # noqa: E402
from searchlight import predict  # noqa: E402
from recover_single import align, build_events  # noqa: E402
from clock_audit import windows  # noqa: E402


def test_adjacency():
    z = pd.DataFrame(dict(trial=[1, 2, 4, 5], deck=[1, 1, 1, 2], run=1))
    v = adjacent(z)
    np.testing.assert_allclose(v.stay_next, [1, np.nan, 0, np.nan], equal_nan=True)
    assert v.known.tolist() == [0, 1, 0, 1]
    assert v.stay_next.count() == 2
    with pytest.raises(ValueError):
        adjacent(z.assign(run=[1, 1, 2, 2]))


def test_history():
    z = pd.DataFrame(dict(deck=[1, 2, 1, 1], outcome=list("DDDK"), run=[1, 1, 2, 2]))
    a = observer(z)
    np.testing.assert_allclose(a.forecast, [0.25, 0.25, 0.4, 1 / 6])
    np.testing.assert_allclose(a.experienced, [0.25, 0.25, 1, 0])
    assert a.revision[0] == pytest.approx(100 / 14)
    assert a.improved[0] == pytest.approx(100 / 12)
    assert observer(z.assign(outcome="Z")).improved[0] == pytest.approx(-25)
    pd.testing.assert_frame_equal(observer(z.iloc[:3]), a.iloc[:3])


def test_polarity():
    k = np.arange(45)
    df = pd.DataFrame(
        dict(
            lapse=0,
            ishigh=1,
            cardvalue=np.tile([2, 5, 7], 15),
            outcome=np.tile([1, 2, 3], 15),
            decisionphase_onset=10 * k,
            feedback_onset=10 * k + 5,
            RT=0.8,
        )
    )
    df.loc[0, "lapse"] = 1
    arch = pd.DataFrame(
        dict(label=np.tile(["loss", "neutral", "gain"], 15), onset=df.feedback_onset)
    )
    arch.loc[0] = ["lapse", 0]
    got = guessing_trials(df, arch)
    assert len(got) == 29 and got.trial.min() == 3
    with pytest.raises(ValueError):
        guessing_trials(df.assign(outcome=4 - df.outcome), arch)


def test_holdout():
    rng = np.random.default_rng(327)
    z = pd.DataFrame(
        dict(
            trial=np.arange(1, 31),
            RT=rng.uniform(size=30),
            ishigh=rng.integers(2, size=30),
            outcome=[1, 3] * 15,
        )
    )
    x = rng.normal(size=(30, 11))
    x[:, 0] = 20 * (z.outcome - 2)
    test = x + rng.normal(scale=0.03, size=x.shape)
    pred = fold(x, test, z, z)
    assert auc(z.outcome.values, pred) > 0.9
    np.testing.assert_allclose(pred, fold(x, test, z, z.assign(outcome=4 - z.outcome)))
    perturbed = test.copy()
    perturbed[-1, :] += 1000
    np.testing.assert_allclose(pred[:-1], fold(x, perturbed, z, z)[:-1])
    a = rotate(x, test, z, z, (np.array([0, 1]), np.array([0, 3])))
    np.testing.assert_allclose(a[0], auc(z.outcome.values, pred))
    np.testing.assert_allclose(
        a[1], auc(z.outcome.values, fold(np.roll(x, 1, 0), np.roll(test, 3, 0), z, z))
    )
    y = rng.normal(size=(30, 1))
    np.testing.assert_allclose(
        (test - x.mean(0)) @ ridge(x, y).T,
        predict(x[None], test[None], y, np.array([11]))[0],
    )


def test_signs():
    assert signflip(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(2 / 16)


def test_unique_run_assignment():
    starts = np.arange(5) * 700.0
    logs = np.r_[starts, 3350] + 90000
    a, b = align(starts, logs)
    np.testing.assert_allclose(a, 0)
    assert np.argmin(b) == 4
    with pytest.raises(ValueError):
        align(starts, logs[[0, 1, 2, 3, 5, 4]])
    with pytest.raises(ValueError):
        align(starts, logs + [0, 0, 0, 0, 0, -12])
    with pytest.raises(ValueError):
        align(starts, logs + [0, 0, 0, 0, 5, 0])


def test_missing_instance_keeps_clock():
    d = pd.DataFrame(
        dict(
            lapse=[1, 0, 0],
            decisionphase_onset=[0.0, 15.0, 40.0],
            feedback_onset=[0.0, 20.0, 45.0],
            outcome=[2, 3, 1],
            RT=[0, 0.7, 0.5],
        )
    )
    a = build_events(d)
    assert a.trial_type.tolist() == ["missed_trial", "choice", "gain", "choice", "loss"]
    assert a.onset.iloc[-1] == 45
    frames = np.arange(1, 273)
    assert windows(frames, d)["full10"] == 2
    gap = windows(frames[frames != 11], d)
    assert gap["full10"] == 1 and gap["loss"] == 1 and gap["win"] == 0
    with pytest.raises(ValueError):
        windows(np.r_[frames, 272], d)
