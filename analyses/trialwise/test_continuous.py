"""Synthetic tests for online decision value, continuous slopes and run diagnostics."""

import numpy as np
import pandas as pd
import pytest

from bonus_value import bonus_values, expected_gain, history_controls
import continuous as ct
from pilot import responses
from sequence_check import values
from visual_diagnostic import diagnose, fir, spatial, PEAK


def test_predictive_value_and_observed_draw():
    counts = np.ones((3, 4), dtype=int)
    np.testing.assert_allclose(expected_gain(counts), 100 / 14)
    rows = pd.DataFrame(dict(deck=[1, 1, 1, 2], outcome=list("DDKZ"), trial=[1, 2, 3, 1]))
    values = bonus_values(rows)
    assert values.change_pp.iloc[2] < 0 < values.evsi_pp.iloc[2]
    assert values.shift_pp.iloc[2] > abs(values.change_pp.iloc[2])
    for i, row in enumerate(rows.itertuples()):
        j = row.deck - 1
        assert values.evsi_pp.iloc[i] == pytest.approx(expected_gain(counts)[j])
        counts[j, "DKXZ".index(row.outcome)] += 1
    future = rows.copy()
    future.loc[2, "outcome"] = "X"
    np.testing.assert_allclose(bonus_values(future).evsi_pp[:3], values.evsi_pp[:3])
    future.loc[2, "deck"] = 3
    np.testing.assert_allclose(history_controls(future)[:3], history_controls(rows)[:3])
    assert not history_controls(rows)[3, :, :4].any()


def test_batch_value_matches_direct_draws():
    rng = np.random.default_rng(11)
    draws = (
        np.stack([rng.multinomial(n, [0.4, 0.3, 0.2, 0.1], size=8) for n in (14, 8, 24)], axis=1)
        + 1
    )
    np.testing.assert_allclose(
        values(draws), np.stack([expected_gain(x) for x in draws]), atol=1e-9
    )


def test_partial_slope_matches_joint_fit():
    rng = np.random.default_rng(17)
    nuisance = np.column_stack([np.ones(36), rng.normal(size=(36, 5))])
    x = nuisance[:, 2] + rng.normal(size=36)
    y = rng.normal(size=(36, 50))
    b, stats = ct.slope(x, nuisance, y)
    direct = np.linalg.lstsq(np.column_stack([x, nuisance]), y, rcond=None)[0]
    np.testing.assert_allclose(b, direct[0], atol=1e-10)
    assert stats["df"] == 29 and 0 < stats["retained"] < 1
    assert ct.slope(nuisance[:, 2], nuisance, y)[0] is None
    assert ct.slope(np.zeros_like(x), nuisance, y)[0] is None


def test_collect_waits_restarts_and_holds(tmp_path, monkeypatch):
    root = tmp_path / "continuous"
    root.mkdir()
    sub = "example"
    audit = tmp_path / "first-level/reliability" / sub
    audit.mkdir(parents=True)
    (audit / "audit.json").touch()
    calls = []

    def stub(batch, sub, task, kind, out):
        calls.append((task, kind))
        pd.DataFrame(
            dict(
                subject=sub,
                task=task,
                method=kind,
                stage="feedback",
                target="dummy",
                adjusted=False,
                roi=list(ct.SOURCES),
                r=np.arange(4) / 10,
            )
        ).to_csv(out / "scores.tsv", sep="\t", index=False)

    monkeypatch.setattr(ct, "analyze", stub)
    monkeypatch.setattr(ct, "eligibility", lambda _: "review")
    assert ct.collect(tmp_path, [sub], set()) == 0
    monkeypatch.setattr(ct, "eligibility", lambda _: "ready")
    for i in [1, 2]:
        path = tmp_path / "feat-lsa" / sub / f"informative_{i}.feat"
        path.mkdir(parents=True)
        (path / "checked.json").touch()
        assert ct.collect(tmp_path, [sub], set()) == 1 + i
    assert ct.collect(tmp_path, [sub], set()) == 3 and len(calls) == 3
    assert calls[-1] == ("informative", "film")
    np.testing.assert_allclose(pd.read_csv(root / "summary.tsv", sep="\t")["median"], 0.15)


def test_visual_time_course_and_slab():
    times = np.arange(326) * 2 + 0.97
    rng = np.random.default_rng(9)
    onset = np.arange(40) * 16 + 4 + rng.uniform(-1, 1, 40)
    rows = pd.DataFrame(
        dict(
            choice_onset=onset,
            rt=rng.uniform(0.5, 2, 40),
            outcome="D",
            trial=np.arange(1, 41),
            onset=onset + rng.uniform(7, 10, 40),
            duration=1.0,
        )
    )
    trials = responses(times, rows.onset, rows.duration)
    dec = responses(times, rows.choice_onset, rows.rt).sum(axis=1)
    x = pd.DataFrame(trials).rename(columns=lambda k: f"t{k}").assign(decisions=dec, intercept=1.0)
    y = -0.6 * trials.sum(axis=1) + 0.8 * dec + 4
    stats, curve, shift = diagnose(times, rows, x, y)
    for key in ("lsa", "pooled", "loo_min", "loo_max", "second_half"):
        assert stats[key] == pytest.approx(-0.6 * PEAK)
    assert shift.loc[shift.partial_r2.idxmax(), "offset"] == 0
    np.testing.assert_allclose(fir(np.array([1, 3, 5]), [0], np.arange(0, 8, 2)).sum(axis=1), 1)
    data = np.column_stack([y, y * 2, rng.normal(size=len(y))])
    result, _ = spatial(data, np.array([True, True, False]), x, 40)
    assert result["with_rest"] == pytest.approx(-0.9 * PEAK)
