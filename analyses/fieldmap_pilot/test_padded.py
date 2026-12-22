"""Synthetic checks of slab extraction, field review and cohort release."""

import json
from pathlib import Path

import numpy as np
import pytest

import cohort
from padded_qc import check_crop


def test_padding_must_preserve_slice_order_and_mask():
    r = np.arange(120).reshape(2, 2, 30)
    extended = np.pad(r, ((0, 0), (0, 0), (13, 13)), mode="edge")
    strip = extended > 45
    mask = r > 45
    check_crop(r, extended, strip, mask)
    for index, match in [(0, "end slices"), (55, "end slices"), (21, "Central slices")]:
        bad = extended.copy()
        bad[:, :, index] += 1
        with pytest.raises(ValueError, match=match):
            check_crop(r, bad, strip, mask)
    with pytest.raises(ValueError, match="mask crop"):
        check_crop(r, extended, strip, ~mask)


def test_field_review():
    record = dict(
        MagnitudeEchoTime=0.00765, MaskFraction=0.24, FieldHzPercentiles1_50_99=[-40, 0, 60]
    )
    cohort.check_field(record)
    for bad in [
        dict(MagnitudeEchoTime=0.00519),
        dict(MaskFraction=0.9),
        dict(FieldHzPercentiles1_50_99=[1, 2, 3]),
    ]:
        with pytest.raises(ValueError):
            cohort.check_field({**record, **bad})


@pytest.mark.parametrize("initial", ["crash", "low", "pass"])
def test_release_requires_both_sentinels(tmp_path, monkeypatch, initial):
    subjects = [f"sub-test{k}" for k in range(19)]
    (tmp_path / "participants.json").write_text(json.dumps(subjects))
    for name in subjects:
        (tmp_path / "jobs" / name).mkdir(parents=True)
    monkeypatch.setattr(cohort, "preflight", lambda batch, subjects: None)
    monkeypatch.setattr(cohort.os, "access", lambda p, mode: True)
    calls = []

    def process(job, env, lock):
        calls.append(job.name)
        assert Path(env["PADDED_BET"]).name == "padded_bet.sh"
        if job.name == subjects[1] and initial == "crash":
            return False
        value = 0.6 if job.name == subjects[1] and initial == "low" else 0.95
        (job / "coverage.json").write_text(
            json.dumps({"common_t1w": {"dorsal": 0.9, "ventral": value}})
        )
        return True

    monkeypatch.setattr(cohort, "process", process)
    if initial == "pass":
        cohort.main(tmp_path, subjects[:2])
        assert sorted(calls) == sorted(subjects)
    else:
        with pytest.raises(ValueError, match="withheld"):
            cohort.main(tmp_path, subjects[:2])
        assert sorted(calls) == subjects[:2]
