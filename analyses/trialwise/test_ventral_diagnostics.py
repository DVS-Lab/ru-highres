"""Synthetic checks of ventral sensitivity and run-independent reliability."""

import json

import numpy as np
import pandas as pd
import pytest

from cross_task import ACT, ICT, labels, score_ids
from information_levels import add_frequency
import ventral_diagnostics as vd


def example():
    rng = np.random.default_rng(883)
    events, patterns = {}, {}
    weights = rng.normal(size=(1, 50))
    for task in (ACT, ICT):
        for run in (1, 2):
            n = 34 + run
            exposure = rng.integers(1, 15, n)
            rows = pd.DataFrame(
                dict(
                    trial=np.arange(1, n + 1),
                    scan=run * 2 - (task == ICT),
                    rt=rng.random(n),
                    fd=rng.random(n),
                    exposure=exposure,
                    deck=rng.integers(1, 4, n),
                    outcome=rng.choice(list("DKXZ"), n),
                    points=rng.integers(1, 5, n),
                )
            )
            prob = add_frequency(rows).programmed
            rows["shift_pp"] = exposure + 0.5 * prob + rng.random(n)
            events[task, run] = rows
            y = rows.points if task == ACT else prob
            patterns[task, run] = y.to_numpy()[:, None] * weights + rng.normal(size=(n, 1))
    return patterns, events


def test_variance_and_partialing():
    _, events = example()
    rows = events[ICT, 1]
    fits = vd.variants(rows)
    base, fraction = fits["standard"]
    unique, reduced = fits["conditional"]
    assert fraction[1] < 0.05 and fits["no_time_exposure"][1][1] > 0.3
    rho = base.y[:, 0] @ base.y[:, 1]
    np.testing.assert_allclose(reduced, fraction * (1 - rho**2), rtol=1e-8)
    assert np.allclose((unique.y.T @ base.y)[[1, 0], [0, 1]], 0)
    np.testing.assert_allclose(
        vd.variants(rows.assign(shift_pp=20 * rows.shift_pp))["standard"][0].y, base.y, atol=1e-10
    )


def test_matches_transfer_and_recovers_pattern():
    arrays, events = example()
    frame, runs = vd.measure(arrays, events)
    assert len(runs) == 2
    standard = frame[frame.model == "standard"].set_index("metric")
    assert (
        standard.loc[["slope_r", "within_r", "transfer_r", "transfer_auc"], "programmed"] > 0.999
    ).all()
    original = score_ids(
        {key: x.T for key, x in arrays.items()},
        {key: labels(rows, key[0]) for key, rows in events.items()},
        np.arange(50)[None],
    )
    np.testing.assert_allclose(
        standard.loc[["transfer_r", "transfer_auc"], ["programmed", "shift_pp"]].to_numpy().T,
        original.mean(axis=(0, 1, 2)),
    )
    arrays[ICT, 2] *= -1
    other, _ = vd.measure(arrays, events)
    reversed = other[other.model == "standard"].set_index("metric")
    assert (reversed.loc[["slope_r", "within_r"], "programmed"] < -0.999).all()


def test_watcher_waits_for_all_runs(tmp_path, monkeypatch):
    subjects = [f"demo{i}" for i in range(19)]
    (tmp_path / "participants.json").write_text(json.dumps(subjects))
    screen = pd.DataFrame(dict(subject=subjects, lower_motion=[True] * 17 + [False] * 2))
    monkeypatch.setattr(vd, "screening", lambda *_: screen)
    ready = set()
    calls = []

    def stub(batch, sub, method):
        calls.append((method, sub))
        return pd.DataFrame(
            [
                dict(
                    subject=sub,
                    method=method,
                    model="standard",
                    metric="within_r",
                    programmed=0.3,
                    shift_pp=0.2,
                    difference=0.1,
                )
            ]
        ), pd.DataFrame([dict(subject=sub)])

    monkeypatch.setattr(vd, "subject", stub)
    monkeypatch.setattr(vd, "ready", lambda batch, sub, task: task == ACT or sub in ready)
    out = tmp_path / "out"

    def complete(seconds):
        assert len(calls) == 19
        ready.update(subjects)

    monkeypatch.setattr(vd.time, "sleep", complete)
    vd.follow(tmp_path, out, True)
    assert len(calls) == len(set(calls)) == 38
    summary = pd.read_csv(out / "summary.tsv", sep="\t")
    assert sorted(summary.n) == [17, 17, 19, 19]
    ready.pop()
    stop = tmp_path / "feat-lsa/logs/cohort.exit"
    stop.parent.mkdir(parents=True)
    stop.write_text("1")
    with pytest.raises(ValueError, match="Incomplete FILM"):
        vd.follow(tmp_path, tmp_path / "second", True)
