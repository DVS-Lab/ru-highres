"""Synthetic checks for within-participant factorial contrasts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_rel

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent,
        here.parent / "pass2",
        here.parent / "cardgame",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]
from striatum import cube, contrasts, factorial, summarize, ROIS, TASKS  # noqa: E402


def test_cube_preserves_pairing_and_rejects_missing_or_duplicate_cells():
    ids = ["second", "first"]
    frame = pd.MultiIndex.from_product(
        [ids, ROIS, TASKS, [1, 2]], names=["subject", "roi", "task", "run"]
    ).to_frame(index=False)
    frame["value"] = np.arange(len(frame))
    np.testing.assert_array_equal(
        cube(frame.sample(frac=1, random_state=41), ids, "value"),
        np.arange(16).reshape(2, 2, 2, 2),
    )
    with pytest.raises(ValueError):
        cube(frame.iloc[1:], ids, "value")
    with pytest.raises(ValueError):
        cube(pd.concat([frame, frame]), ids, "value")


def test_interaction_cancels_all_additive_terms():
    rng = np.random.default_rng(189)
    scores = rng.normal(size=(19, 2, 2))
    scores[:, 0, 0] += 1
    shifted = scores + rng.normal(size=(19, 2, 1)) + rng.normal(size=(19, 1, 2))
    first = contrasts(scores)
    second = contrasts(shifted)
    np.testing.assert_allclose(first["interaction"], second["interaction"])
    gap = shifted[:, 0] - shifted[:, 1]
    expected = ttest_rel(gap[:, 0], gap[:, 1])
    r = factorial(shifted)
    assert r["df2"] == 18 and r["df1"] == 1
    np.testing.assert_allclose(
        [r["F"], r["F_p"]], [expected.statistic**2, expected.pvalue]
    )
    rows = pd.DataFrame(summarize(shifted, "main", "ar", "both")).set_index("contrast")
    assert set(rows.holm2.dropna().index) == {"ACT_gap", "ICT_gap"}
    np.testing.assert_allclose(
        rows.loc["interaction", "mean"], (gap[:, 0] - gap[:, 1]).mean()
    )


def test_large_regional_difference_is_not_task_moderation():
    x = np.array([[[6.0, 4.0], [3.0, 1.0]], [[2.0, 4.0], [1.0, 3.0]]])
    a = contrasts(x)
    np.testing.assert_allclose(a["average_gap"], [3, 1])
    np.testing.assert_allclose(a["interaction"], 0)
