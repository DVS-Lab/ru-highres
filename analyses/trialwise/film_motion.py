"""Refit the checked whole-slab FILM data with 24 realignment terms only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import nibabel as nib
import numpy as np

from feat_lsa import design, fit_stats, image
from feat_queue import capacity
from feedback import TASKS, check
from manuscript_stats import tsv
from review_nuisance import motion24


def validate(before, after):
    check(after.shape == (326, before.shape[1] + 18), "Unexpected design size")
    np.testing.assert_allclose(after[:, : before.shape[1]], before, atol=1e-10, rtol=0)


def checked(path, job):
    sub, task, i = job
    report = json.loads((path / "checked.json").read_text())
    check(
        (report["subject"], report["task"], report["run"]) == (sub, task, i),
        "Mismatched run",
    )
    return report


def fit(batch, root, job):
    start = time.monotonic()
    sub, task, i = job
    key = f"{task}_{i}"
    old = batch / "feat-lsa" / sub / f"{key}.feat"
    ref_check = checked(old, job)
    out = root / sub / old.name
    out.mkdir(parents=True, mode=0o700)
    (out / "logs").mkdir()
    events = tsv(old / "trials.tsv")
    check(
        len(events) == ref_check["trials"]
        and np.array_equal(events.pe, np.arange(1, len(events) + 1)),
        "Trial count mismatch",
    )
    frame = tsv(batch / "first-level/reliability" / sub / f"{key}_lsa.tsv")
    x = design(motion24(frame), events, out)
    validate(tsv(old / "columns.tsv").to_numpy(), x)
    check(
        (out / "design.con").exists() and ref_check["dof"] - 18 > 0, "Check residual df"
    )
    for file in ("mask", "mean_func", "nonpositive", "filtered_func_data"):
        name = file + ".nii.gz"
        shutil.copyfile(old / name, out / name)
    ref = nib.load(out / "mask.nii.gz")
    mask = ref.get_fdata() > 0
    excluded = image(out / "nonpositive.nii.gz", ref) > 0
    mean = image(out / "mean_func.nii.gz", ref).astype(float)
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        idx = tuple(grid["indices"].T)
        np.testing.assert_allclose(ref.affine, grid["affine"], atol=1e-4)
    check(
        mask.sum() == ref_check["mask"]
        and mask[idx].all()
        and (mean[mask] > 0).all()
        and len(idx[0]) == ref_check["voxels_roi"],
        "Changed support",
    )
    fit_stats(
        out,
        sub,
        task,
        i,
        events,
        x,
        ref,
        idx,
        mask,
        mean,
        excluded,
        start,
        realignment_terms=24,
        baseline_dof=ref_check["dof"],
    )


def launch(batch, root, job):
    sub, task, i = job
    with (root / f"{sub}_{task}_{i}.log").open("x") as log:
        cmd = [
            sys.executable,
            "-B",
            "-u",
            __file__,
            batch,
            root,
            "--run",
            sub,
            task,
            str(i),
        ]
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode


def queue(batch, root, workers):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(subjects) == len(set(subjects)) == 19, "Unexpected cohort")
    root.mkdir(mode=0o700, exist_ok=True)
    jobs = [(s, t, i) for s in subjects for t in TASKS for i in [1, 2]]
    pending = []
    with (root / "queue.lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for job in jobs:
            sub, task, i = job
            key = Path(sub) / f"{task}_{i}.feat"
            before = checked(batch / "feat-lsa" / key, job)
            if (root / key).exists():
                report = checked(root / key, job)
                check(
                    report["realignment_terms"] == 24
                    and report["baseline_dof"] == before["dof"],
                    "Prior fit mismatch",
                )
            else:
                pending.append(job)
        active = {}
        failed = []
        deadline = time.monotonic() + 72 * 3600
        while pending or active:
            for job, f in list(active.items()):
                if f.done():
                    if f.result():
                        failed.append(job)
                        print("Failed", job, flush=True)
                    del active[job]
            check(time.monotonic() < deadline, "Queue timeout")
            if pending and len(active) < workers and capacity(root):
                job = pending.pop(0)
                print(time.ctime(), "starting", job, flush=True)
                active[job] = pool.submit(launch, batch, root, job)
            status = dict(
                active=list(active),
                failed=failed,
                pending=len(pending),
                checked=len(jobs) - len(pending) - len(active) - len(failed),
            )
            temp = root / "status.tmp"
            temp.write_text(json.dumps(status))
            temp.replace(root / "status.json")
            if pending or active:
                time.sleep(4)
        check(not failed, "Check failed runs")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    p.add_argument("--run", nargs=3)
    args = p.parse_args()
    if args.run:
        s, t, r = args.run
        fit(args.batch, args.root, (s, t, int(r)))
    else:
        queue(args.batch, args.root, args.workers)
