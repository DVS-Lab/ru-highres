"""Stage the archived imaging cohort in independent, non-overwriting workspaces."""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from stage import TASKS, check, write_json


def inputs(bids, subject):
    for task in TASKS:
        for run in ("01", "02"):
            path = bids / subject / "func" / f"{subject}_task-{task}_run-{run}_bold.nii.gz"
            img = nib.load(path)
            check(
                img.shape == (128, 128, 30, 326)
                and np.allclose(img.header.get_zooms()[2:], (1.8, 2)),
                "Unverified slab geometry",
            )


def prepare(bids, models, batch):
    subjects = sorted(p.name for p in models.glob("sub-*") if p.is_dir())
    check(len(subjects) == 19, "Check original imaging cohort membership")
    check(not batch.resolve().is_relative_to(bids.resolve()), "Keep output outside BIDS")
    check(not (batch / "participants.json").exists(), "Existing batch")
    check(shutil.disk_usage(batch).free > 450 * 2**30, "Insufficient free disk")
    for subject in subjects:
        inputs(bids, subject)
        check(not (batch / "jobs" / subject).exists(), "Existing job")

    def stage_one(subject):
        dest = batch / "jobs" / subject
        (dest / "logs").mkdir(parents=True, mode=0o700)
        with (dest / "logs/stage.log").open("x") as stream:
            r = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    Path(__file__).with_name("stage.py"),
                    bids,
                    subject,
                    dest / "pilot",
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        print(subject, "stage", r.returncode, flush=True)
        return r.returncode

    with ThreadPoolExecutor(max_workers=4) as pool:
        errors = list(pool.map(stage_one, subjects))
    check(not any(errors), "Inspect staging logs before launch")
    write_json(batch / "participants.json", subjects)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bids", "models", "batch"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
