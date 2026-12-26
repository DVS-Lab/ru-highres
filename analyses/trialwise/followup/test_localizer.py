"""Synthetic checks for fixed monetary selection and dependent comparisons."""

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
        here.parent / "cardgame",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]

import localizer as loc  # noqa: E402


def test_top_third_stable_with_negative_scores():
    np.testing.assert_array_equal(
        loc.top([-0.5, -0.2, -0.2, -0.9, -0.1, -0.2, -0.7]),
        [False, True, True, False, True, False, False],
    )
    with pytest.raises(ValueError):
        loc.top([0.0, 1.0, np.nan])


def test_signed_map_recovers_gain_minus_loss_despite_drift():
    rng = np.random.default_rng(91)
    y = rng.normal(size=(240, 5))
    signal = np.arange(-4, 5)
    betas = rng.normal(size=(5, len(signal)))
    betas[2] = betas[0] + signal
    response = y @ betas + rng.normal(scale=1e-6, size=(len(y), len(signal)))
    mean, operator = loc.signed_fit(y, response)
    np.testing.assert_allclose(operator @ response, signal, atol=1e-5)
    np.testing.assert_allclose(mean, signal.mean(), atol=1e-5)


def test_random_masks_paired_across_targets():
    v = np.arange(12.0)
    sel = loc.top(v)
    g = loc.size_check(np.column_stack([v, 5 - 2 * v]), sel, 0)
    assert g.shape == (loc.DRAWS + 1, 2)
    np.testing.assert_allclose(g[0, 0], v[sel].mean() - v.mean())
    np.testing.assert_allclose(g[:, 1], -2 * g[:, 0], atol=1e-12)
    assert np.std(g[1:, 0]) > 0


def test_gain_is_a_paired_difference_after_averaging(monkeypatch):
    rng = np.random.default_rng(15)
    records = []
    for i in range(17):
        for run in (1, 2):
            for target in ["points", "expectedness"]:
                base = rng.normal()
                for mask, factor in [
                    ("localized", 1),
                    ("anatomical", 0),
                    ("remaining", -0.5),
                ]:
                    v = base + factor * (
                        (1 if target == "points" else -2) * run + i * 0.001
                    )
                    records.append(
                        dict(
                            subject=i,
                            run=run,
                            target=target,
                            mask=mask,
                            ar=v,
                            film=v,
                            level=v,
                        )
                    )
    saved = {}
    monkeypatch.setattr(
        loc, "put", lambda name, rows: saved.update({name: pd.DataFrame(rows)})
    )
    loc.comparisons(pd.DataFrame(records))
    d = (
        saved["comparison"]
        .query("mask=='gain' and method=='ar' and run=='both'")
        .set_index("target")
    )
    assert d.loc["points", "n"] == 17
    np.testing.assert_allclose(d.loc["points", "mean"], 1.508)
    np.testing.assert_allclose(d.loc["expectedness", "mean"], -2.992)
    np.testing.assert_allclose(d.loc["difference", "mean"], 4.5)
    assert d.holm2.notna().sum() == 2
