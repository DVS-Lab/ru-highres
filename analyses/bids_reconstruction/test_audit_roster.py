"""Synthetic coverage and motion checks, without real participant records."""

import pytest
from scipy.io import savemat

from audit_roster import audit, roster, run_fd, upper_fence


def test_non_nested_samples_and_partial_runs(tmp_path):
    p = tmp_path / "participants.tsv"
    p.write_text("participant_id\nsub-roster\nsub-partial\n")
    logs = tmp_path / "logs/9999"
    logs.mkdir(parents=True)
    savemat(logs / "9999_afffeedback_1.mat", {"data": [1, 2, 3]})
    ev = tmp_path / "EVfiles/sub-9999"
    ev.mkdir(parents=True)
    (ev / "quartile_subj_run1.tsv").touch()
    f = tmp_path / "derivatives/fmriprep/sub-partial/func"
    f.mkdir(parents=True)
    (f / "sub-partial_task-affective_run-1_desc-confounds_regressors.tsv").write_text(
        "framewise_displacement\nn/a\n0.2\n0.4\n"
    )
    rows, runs, people = audit(tmp_path, logs.parent, p)
    record = {r["subject"]: r for r in rows}
    assert len(rows) == 3 and runs is None and people is None
    assert record["sub-roster"]["mean_available_fd"] is None
    assert record["sub-partial"]["mean_available_fd"] == pytest.approx(0.3)
    assert record["sub-partial"]["complete_mean_fd_flag"] is None
    assert not record["sub-9999"]["in_imaging_roster"]
    assert (
        record["sub-9999"]["raw_trials"] == 3 and record["sub-9999"]["rank_tables"] == 1
    )


def test_roster_and_motion_guardrails(tmp_path):
    p = tmp_path / "table.tsv"
    p.write_text("participant_id\nsub-same\nsub-same\n")
    with pytest.raises(ValueError):
        roster(p)
    p.write_text("framewise_displacement\nn/a\n0.4\nnan\n")
    with pytest.raises(ValueError):
        run_fd(p)
    assert upper_fence([1, 2, 3, 4, 50]) == pytest.approx(7)
