"""Synthetic checks of pairing, ROI eligibility and individual change scores."""

import numpy as np
import pandas as pd
import pytest

import map_repeatability as repeat
from map_repeatability import slopes
from reward_review import compare, contrasts, MEASURES, REGIONS, trends


def test_append_only_checked_voxels_to_cached_maps(tmp_path, monkeypatch):
    rows = pd.DataFrame({"run": [1, 1], "pe": [1, 2]})
    cached = np.array([[5], [6]])
    mask = np.array([True, False, True])
    monkeypatch.setattr(repeat, "film_trials", lambda *args: [(rows, cached)])
    monkeypatch.setattr(repeat, "voxels", lambda *args: mask)
    monkeypatch.setattr(repeat, "trial_rows", lambda path, frame: frame)
    monkeypatch.setattr(repeat, "patterns", lambda *args: np.array([[1, 2], [3, 4]]))
    args = tmp_path, "affective", rows, 1
    assert next(repeat.complete_runs(*args, None))[1] is cached
    data = next(repeat.complete_runs(*args, (None, mask)))[1]
    np.testing.assert_array_equal(data, [[5, 1, 2], [6, 3, 4]])
    with pytest.raises(ValueError, match="Missing support"):
        next(repeat.complete_runs(*args, (None, ~mask)))


def test_region_specific_missingness_and_sign():
    wide = pd.DataFrame(
        dict(
            ventral=[1, 2, 3],
            dorsal=[0.2, 0.1, 0.3],
            anterior=[0.4, np.nan, 0.8],
            posterior=[0.6, 0.5, 0.4],
        )
    )
    x = contrasts(wide)
    assert len(x["ventral_minus_dorsal"]) == 3
    assert list(x["anterior_minus_posterior"].index) == [0, 2]
    np.testing.assert_allclose(x["striatum_minus_hippocampus"], [0.1, 1.05])


def test_pair_before_difference():
    base = pd.DataFrame(
        dict(
            subject=list("abcde"),
            roi="anterior",
            mode="pattern",
            coverage=[0.5, 1, 0.49, 1, 1],
        )
    )
    for k in MEASURES:
        base[k] = [0.2, 0.3, 0.6, 0.5, 0.7]
    old = base.iloc[[3, 2, 0, 1]].copy()
    old.held_out_auc = [0.3, 0.5, 0.4, 0.2]
    data = pd.DataFrame(compare(base, old, 0.5))
    x = data[data.metric == "held_out_auc"].set_index("model")
    assert x.loc["film", "n"] == 4
    assert x.loc["change", "n"] == 3
    assert x.loc["archive_matched", "mean"] == pytest.approx(0.3)
    assert x.loc["change", "mean"] == pytest.approx(1 / 30)
    assert x.loc["change", "reference"] == 0
    assert x.loc["film_matched", "reference"] == 0.5
    with pytest.raises(ValueError):
        compare(base, pd.concat([old, old]), 0)


def test_trend_family_per_scheme():
    frame = pd.DataFrame(
        dict(
            model=scheme,
            roi=roi,
            subject=i,
            coverage=0.49 if roi == "anterior" and i == 0 else 0.5,
            diagonal_trend_affective=0.25 + 0.01 * i if roi == "ventral" else i - 2,
            diagonal_trend_informative=2 - i,
        )
        for scheme in ["count_rank", "programmed"]
        for roi in REGIONS
        for i in range(5)
    )
    result = trends(frame)
    assert result.groupby("model").size().eq(8).all()
    assert result[result.roi == "anterior"].n.eq(4).all()
    strongest = result.loc[result.groupby("model").p.idxmin()]
    np.testing.assert_allclose(strongest.holm_eight, 8 * strongest.p)
    with pytest.raises(ValueError, match="Incomplete trend family"):
        trends(frame[frame.roi != "posterior"])


def test_matched_slope_maps():
    rng = np.random.default_rng(4)
    runs = []
    for run in [1, 2]:
        x = pd.DataFrame(
            dict(
                run=run,
                points=rng.normal(size=40),
                rt=rng.random(40),
                fd=rng.random(40),
                exposure=rng.integers(0, 10, 40),
                deck=rng.integers(1, 4, 40),
                trial=np.arange(1, 41),
            )
        )
        runs.append(
            (x, x.points.to_numpy()[:, None] * np.array([2, 1, 3, 2 * run - 3, 0]))
        )
    masks = {"a": np.arange(5) < 3, "b": np.arange(5) >= 3}
    a, b = slopes(runs, ["points"], "affective", masks)
    assert a["value"] == pytest.approx(1)
    assert b["value"] == pytest.approx(-1)
    with pytest.raises(ValueError, match="run order"):
        list(slopes(runs[::-1], ["points"], "affective", masks))
