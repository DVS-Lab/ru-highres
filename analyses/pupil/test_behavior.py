"""Synthetic tests for task order, prospective scoring and postscan coding."""

import numpy as np
import pandas as pd
import pytest

from evidence import comparisons
from postscan import postscan_summary
from responses import paired_effects
from sampling import design, expected_shift, evaluate
from task_contrast import persistence, transfer


def test_expected_shift_and_no_lookahead():
    counts = np.ones((3, 4), int)
    after = counts.copy()
    after[0, 0] += 1
    expected = np.abs(comparisons(after) - 0.5).mean() * 100
    np.testing.assert_allclose(expected_shift(counts), expected)
    rows = pd.DataFrame(
        dict(
            deck=[1.0, 2.0, np.nan, 3.0, 2.0],
            outcome=["D", "X", None, "D", "K"],
            trial=[1, 2, 3, 4, 1],
        )
    )
    x, y = design(rows, "informative")
    rows.loc[1, "outcome"] = "D"
    altered, _ = design(rows, "informative")
    np.testing.assert_allclose(x[:2], altered[:2])
    assert not np.allclose(x[2, :, -1], altered[2, :, -1])
    assert not x[2:, :, 3].any()
    assert y.tolist() == [0, 1, 2, 1]
    assert x[-1, :, 4].sum() == 3


def test_paired_screens_and_order():
    rng = np.random.default_rng(3)
    blocks = []
    for person in range(3):
        for i, task in enumerate(["affective", "informative"]):
            if person == 2 and i == 1:
                continue
            for run in (1, 2):
                value = rng.normal(size=25)
                blocks.append(
                    pd.DataFrame(
                        dict(
                            task=task,
                            person=person,
                            run=run,
                            scan=2 * (run - 1) + 1 + ((person + i) % 2),
                            usable=True,
                            trial=np.arange(25),
                            baseline=rng.normal(30, 1, 25),
                            latency=rng.random(25),
                            outcome="K",
                            points=value,
                            shift_pp=value,
                            pupil=value * (1 + i) / value.std(ddof=1),
                        )
                    )
                )
    data = pd.concat(blocks, ignore_index=True)
    result = paired_effects(data)
    assert result.affective_first.tolist() == [True, False]
    np.testing.assert_allclose(result.difference, -1)
    data.loc[0, "scan"] = 2
    with pytest.raises(ValueError, match="alternation"):
        paired_effects(data)


def test_premium_condition_and_balance():
    args = [
        np.ones(12),
        np.repeat([1, 0], [8, 4]),
        np.repeat([1, 2], 54),
        np.repeat([0, 1], 54),
        np.repeat([1, 7], 54),
    ]
    result = postscan_summary(*args)
    assert result["points_premium"] == 0 and result["information_premium"] == 54
    args[-1][0] = 7
    with pytest.raises(ValueError, match="premium"):
        postscan_summary(*args)


def test_choice_loss_uniform_without_utility_differences():
    samples = [(np.ones((5, 3, 10)), np.array([0, 1, 2, 1, 0])) for _ in range(3)]
    result, gains = evaluate(samples)
    assert result["choices"] == 15
    assert result["with_shift"] == pytest.approx(np.log(3))
    np.testing.assert_allclose(gains, 0)


def test_run_transfer_keeps_mapping_and_freezes_first_run():
    rows = pd.DataFrame(dict(run=[1] * 3 + [2] * 3, deck=[1, 2, 3] * 2, outcome=list("DKXDKX")))
    score = transfer(rows, "informative")
    assert score["identity_gain"] == pytest.approx(2 / 3)
    assert score["over_pool"] == pytest.approx(np.log2(7 / 5))
    rows.loc[3:, "deck"] = [3, 1, 2]
    assert transfer(rows, "informative")["identity_gain"] < 0
    rows["outcome"] = "D"
    assert transfer(rows, "informative")["identity_gain"] == pytest.approx(0)


def test_persistence_uses_only_eligible_transitions():
    rng = np.random.default_rng(5)
    points = np.tile([1, 4], 40)
    rows = pd.DataFrame(
        dict(
            points=points,
            trial=np.tile(np.arange(1, 41), 2),
            run=np.repeat([1, 2], 40),
            exposure=rng.integers(0, 30, 80),
            rt=rng.random(80),
            legacy_repeat=rng.integers(0, 2, 80),
            deck=rng.integers(1, 4, 80),
            stay_next=(points == 4).astype(float),
        )
    )
    rows.loc[rows.trial == 40, "stay_next"] = np.nan
    expected = rows.stay_next.std() * 100
    rows.loc[rows.trial == 40, "points"] = 1
    for value in persistence(rows, "affective").values():
        assert value == pytest.approx(expected)
