"""Synthetic checks for run-level GLMs and admission to the first-level queue."""

import json

import numpy as np
import pandas as pd
import pytest

from estimates import conditions, eligibility, grid_rois, roi_policy
from pilot import lss, responses
from reliability import audit_run, follow, metrics


def test_joint_levels_with_miss_and_confounds(tmp_path):
    times = np.arange(160) * 2 + 0.97
    rng = np.random.default_rng(5)
    choices = 4 + np.arange(16) * 17
    labels = np.tile([4, 2, 1, 3], 4)
    events = pd.DataFrame(
        dict(
            choice_onset=choices,
            choice_duration=1.5,
            outcome=labels.astype(str),
            onset=choices + 6,
            duration=1.0,
            legacy_level=labels,
        )
    )
    events.loc[2, "outcome"] = None
    events.loc[2, "onset"] = np.nan
    conf = rng.normal(size=(len(times), 2))
    target = rng.normal(size=(4, 7))
    fb = responses(times, choices + 6, np.ones(16))
    fb[:, 2] = 0
    choice = responses(times, choices, np.full(16, 1.5))
    signal = (
        fb @ target[labels - 1]
        + 2
        + choice.sum(axis=1)[:, None]
        + 3 * choice[:, [2]]
        + conf @ rng.normal(size=(2, 7))
    )
    beta, residual, stats = conditions(events, times, conf, signal)
    np.testing.assert_allclose(beta, target, atol=1e-9)
    np.testing.assert_allclose(residual, 0, atol=1e-9)
    assert stats["counts"] == [3, 4, 4, 4]
    events = events.assign(trial=np.arange(1, 17), rt=1.5)
    saved, _ = lss(events, times, conf, signal)
    args = events, times, conf, ["a", "b"], signal
    fits, audit = audit_run(*args, saved, beta, tmp_path / "run")
    np.testing.assert_allclose(fits["lsa"], target, atol=1e-9)
    np.testing.assert_allclose(
        np.load(tmp_path / "run_lsa_betas.npy"), np.delete(target[labels - 1], 2, axis=0), atol=1e-9
    )
    diag = pd.read_csv(tmp_path / "run_diagnostics.tsv", sep="\t")
    assert diag.trial.iloc[2] == 4 and diag.gap_s.iloc[2] == 34
    assert (diag.lsa_vif >= diag.lss_vif - 1e-9).all()
    assert audit["max_abs_error"] < 1e-9
    assert audit["lsa_columns"] - audit["lss_columns"] == 13
    x = pd.read_csv(tmp_path / "run_lss.tsv", sep="\t")
    assert list(x) == ["target_1", "other_outcomes", "decisions", "misses", "intercept", "a", "b"]
    np.testing.assert_allclose(x.other_outcomes, fb[:, 1:].sum(axis=1), atol=1e-12)
    with pytest.raises(AssertionError):
        audit_run(*args, saved[::-1], beta, tmp_path / "bad")
    with pytest.raises(ValueError, match="Non-estimable"):
        conditions(events, times, np.column_stack([conf, fb[:, labels == 2].sum(axis=1)]), signal)
    with pytest.raises(ValueError, match="Missing"):
        conditions(events.assign(legacy_level=1), times, conf, signal)


def test_qc_gate_requires_all_runs_and_no_flags(tmp_path):
    def record(name, values):
        (tmp_path / name).write_text(json.dumps(values))

    for step, want in [("queued", "waiting"), ("coverage", "waiting"), ("failed", "failed")]:
        record("status.json", dict(step=step))
        assert eligibility(tmp_path) == want
    coverage = dict(anterior=0.96, posterior=1.0, dorsal=1.0, ventral=1.0, accumbens=0.95)
    record("status.json", dict(step="complete", coverage=coverage, review=[]))
    record("coverage.json", dict(common_t1w=coverage, review=["anterior"]))
    assert eligibility(tmp_path) == "review"
    record("coverage.json", dict(common_t1w=coverage, review=[]))
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/pilot.exit").write_text("0")
    runs = {
        f"task-{task}_run-{run:02}": dict(volumes_per_space=326)
        for task in ["affective", "informative"]
        for run in (1, 2)
    }
    record("checks.json", dict(runs=runs))
    with pytest.raises(ValueError, match="padding"):
        eligibility(tmp_path)
    for k in runs:
        (tmp_path / "work/padding-audit" / k).mkdir(parents=True)
    assert eligibility(tmp_path) == "ready"
    coverage.update(anterior=0.79, ventral=0.8)
    record("status.json", dict(step="complete", coverage=coverage, review=["anterior"]))
    record("coverage.json", dict(common_t1w=coverage, review=["anterior"]))
    assert eligibility(tmp_path) == "review"
    policy = roi_policy(tmp_path)
    assert policy["included"] == ["posterior", "dorsal", "ventral"]
    record("roi_eligibility.json", dict(policy, excluded=[]))
    with pytest.raises(ValueError, match="Stale"):
        eligibility(tmp_path)
    record("roi_eligibility.json", policy)
    assert eligibility(tmp_path) == "ready"
    record("status.json", dict(step="complete", coverage=coverage, review=["anterior", "motion"]))
    with pytest.raises(ValueError, match="Review"):
        eligibility(tmp_path)
    record("status.json", dict(step="complete", coverage=coverage, review=["anterior"]))
    runs.popitem()
    record("checks.json", dict(runs=runs))
    with pytest.raises(ValueError, match="volume"):
        eligibility(tmp_path)


def test_grid_rejects_missing_or_reintroduced_roi():
    grid = dict(posterior=True, ventral=True, dorsal=True)
    with pytest.raises(ValueError, match="grid"):
        grid_rois(grid)
    grid["excluded"] = np.array(["anterior"])
    assert grid_rois(grid) == ["posterior", "dorsal", "ventral"]
    with pytest.raises(ValueError, match="grid"):
        grid_rois(dict(grid, anterior=True))


def test_remove_shared_response():
    rng = np.random.default_rng(19)
    levels = rng.normal(size=(4, 50))
    background = 100 * rng.normal(size=50)
    common = metrics(np.stack([levels + background, background - levels]))
    assert common["mean_r"] > 0.99
    assert common["centered_r"] == pytest.approx(-1)
    assert common["slope_r"] == pytest.approx(-1)
    same = metrics(np.stack([levels, levels]))
    for r in same.values():
        assert r == pytest.approx(1)
    assert np.isnan(metrics(np.ones((2, 4, 6)))["centered_r"])


def test_watch_only_published_complete_cases(tmp_path, monkeypatch):
    first = tmp_path / "first-level"
    first.mkdir()
    calls = []

    def stub(batch, sub, out):
        calls.append(sub)
        (out / "scores.tsv").write_text(f"subject\n{sub}\n")

    monkeypatch.setattr("reliability.measure", stub)
    states = {"one": "complete", "two": "waiting", "three": "review"}
    (tmp_path / "participants.json").write_text(json.dumps(list(states)))
    (first / "status.json").write_text(json.dumps(states))

    def finish(seconds):
        states["two"] = "complete"
        (first / "status.json").write_text(json.dumps(states))

    monkeypatch.setattr("reliability.time.sleep", finish)
    assert follow(tmp_path, True) == 0
    assert follow(tmp_path, False) == 0
    assert calls == ["one", "two"]
    assert (first / "reliability/scores.tsv").read_text() == "subject\none\ntwo\n"
