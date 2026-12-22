"""Synthetic cases for the optional third worker and its handoff."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from prefetch import pending, ready


def test_gate_and_tail(tmp_path):
    labels = [f"sub-case{i}" for i in range(19)]
    for i, label in enumerate(labels):
        job = tmp_path / "jobs" / label
        (job / "logs").mkdir(parents=True)
        state = "queued" if i >= 2 else "complete"
        (job / "status.json").write_text(json.dumps({"step": state}))
        (job / "coverage.json").write_text(
            json.dumps({"common_t1w": {"dorsal": 0.85, "ventral": 0.93}})
        )
    ready(tmp_path, labels, labels[:2])
    with pytest.raises(ValueError, match="QC incomplete"):
        ready(tmp_path, labels, labels[1:3])
    (tmp_path / "jobs" / labels[0] / "coverage.json").write_text(
        json.dumps({"common_t1w": {"dorsal": 0.79, "ventral": 1}})
    )
    with pytest.raises(ValueError, match="Initial QC failed"):
        ready(tmp_path, labels, labels[:2])
    for label in reversed(labels[4:]):
        chosen = pending(tmp_path, labels)
        assert chosen.name == label
        (chosen / "logs/pilot.log").touch()
    assert pending(tmp_path, labels) is None


@pytest.mark.skipif(not shutil.which("flock"), reason="Linux queue uses flock")
def test_qc_handoff(tmp_path):
    job = tmp_path / "jobs/sub-test"
    for path in ["pilot/input/sub-test", "derivatives/sub-test", "work/padding-audit", "logs"]:
        (job / path).mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/enable-prefetch").touch()
    wrapper = tmp_path / "bet"
    wrapper.write_text("placeholder")
    env = dict(
        os.environ,
        PADDED_BET=str(wrapper),
        FMRIPREP_IMAGE=str(wrapper),
        FS_LICENSE=str(wrapper),
        TEMPLATEFLOW_HOME=str(tmp_path),
        RU_PREFETCH="0",
    )
    logs = job / "logs"
    (logs / "pilot.log").write_text("first")
    (logs / "prefetched").write_text("test")
    (logs / "extraction.sha256").write_text(
        f"{hashlib.sha256(wrapper.read_bytes()).hexdigest()}  {wrapper}\n"
    )
    cmd = ["bash", Path(__file__).with_name("run.sh"), job, "test"]
    for result in [1, 0]:
        (logs / "pilot.exit").write_text(str(result))
        assert subprocess.run(cmd, env=env).returncode == result
    wrapper.write_text("different")
    assert subprocess.run(cmd, env=env).returncode != 0
    assert (logs / "pilot.log").read_text() == "first"
