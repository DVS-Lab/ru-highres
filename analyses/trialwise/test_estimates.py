"""Synthetic checks for run-level GLMs and admission to the first-level queue."""

import json

import numpy as np
import pandas as pd
import pytest

from estimates import conditions, eligibility
from pilot import responses


def test_joint_levels_with_miss_and_confounds():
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
    runs.popitem()
    record("checks.json", dict(runs=runs))
    with pytest.raises(ValueError, match="volume"):
        eligibility(tmp_path)
