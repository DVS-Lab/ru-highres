"""Reconcile the imaging roster, raw logs, derived events and archived fits by ID."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def roster(path):
    with path.open(encoding="utf-8-sig") as stream:
        labels = [
            r["participant_id"].strip() for r in csv.DictReader(stream, delimiter="\t")
        ]
    if (
        not labels
        or len(set(labels)) != len(labels)
        or any(
            not s.startswith("sub-") or not s[4:].isascii() or not s[4:].isalnum()
            for s in labels
        )
    ):
        raise ValueError("Empty, invalid or duplicate participant ID")
    return set(labels)


def run_fd(path):
    with path.open() as stream:
        values = [
            r["framewise_displacement"] for r in csv.DictReader(stream, delimiter="\t")
        ]
    if values and values[0] in ("n/a", ""):
        values.pop(0)
    fd = np.asarray(values, dtype=float)
    if not fd.size or not np.isfinite(fd).all() or np.any(fd < 0):
        raise ValueError("Incomplete motion record")
    return float(fd.mean())


def upper_fence(values):
    if len(values) < 4:
        return None
    q1, q3 = np.quantile(values, [0.25, 0.75])
    return float(q3 + 1.5 * (q3 - q1))


def audit(project, behavior, participants):
    enrolled = roster(participants)
    deriv = project / "derivatives"
    qc = participants.parent / "derivatives/mriqc/derivatives"
    ids = enrolled.copy()
    for root in (
        project / "bids",
        project / "EVfiles",
        deriv / "fsl",
        deriv / "fmriprep",
    ):
        ids.update(p.name for p in root.glob("sub-*") if p.is_dir())
    ids.update(
        "sub-" + p.name for p in behavior.iterdir() if p.name.isdecimal() and p.is_dir()
    )
    rows, runs = [], []
    for sub in sorted(ids):
        label = sub[4:]
        logs = sorted((behavior / label).glob(f"{label}_*feedback_*.mat"))
        counts = [
            len(loadmat(f, variable_names=["data"], simplify_cells=True)["data"])
            for f in logs
        ]
        ev = project / "EVfiles" / sub
        rank = sum((ev / f"quartile_subj_run{i}.tsv").is_file() for i in (1, 2))
        images = events = fits = iqms = 0
        motion = []
        for task, model in [("affective", "01"), ("informative", "03")]:
            for i in (1, 2):
                stem = f"{sub}_task-{task}_run-{i:02}"
                short = f"{sub}_task-{task[:3]}_run-{i:02}"
                images += (
                    project / "bids" / sub / "func" / f"{stem}_bold.nii.gz"
                ).is_file()
                events += (ev / "func" / f"{short}_events.tsv").is_file()
                feat = f"L1_task-{task[:3]}_model-{model}_run-{i:02}.feat"
                fits += (deriv / "fsl" / sub / feat / "design.mat").is_file()
                iqm = qc / f"{stem}_bold.json"
                if iqm.is_file():
                    metrics = json.loads(iqm.read_text())
                    iqms += all(np.isfinite(metrics[k]) for k in ("fd_mean", "tsnr"))
                file = f"{sub}_task-{task}_run-{i}_desc-confounds_regressors.tsv"
                path = deriv / "fmriprep" / sub / "func" / file
                if path.is_file():
                    motion.append(run_fd(path))
        if sub in enrolled:
            runs.extend(motion)
        rows.append(
            dict(
                subject=sub,
                in_imaging_roster=sub in enrolled,
                raw_logs=len(logs),
                raw_trials=sum(counts),
                rank_tables=rank,
                task_events=events,
                task_images=images,
                confounds=len(motion),
                mriqc_runs=iqms,
                feat_designs=fits,
                mean_available_fd=float(np.mean(motion)) if motion else None,
                max_run_mean_fd=max(motion, default=None),
            )
        )

    # Distinct estimands: pooled runs and equal-weight people with all four runs.
    run_limit = upper_fence(runs)
    person_limit = upper_fence(
        [
            r["mean_available_fd"]
            for r in rows
            if r["in_imaging_roster"] and r["confounds"] == 4
        ]
    )
    for r in rows:
        eligible = r["in_imaging_roster"]
        r["any_run_fd_flag"] = (
            r["max_run_mean_fd"] > run_limit
            if eligible and r["confounds"] and run_limit is not None
            else None
        )
        r["complete_mean_fd_flag"] = (
            r["mean_available_fd"] > person_limit
            if eligible and r["confounds"] == 4 and person_limit is not None
            else None
        )
    return rows, run_limit, person_limit


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "behavior", "participants", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows, run_limit, person_limit = audit(
        args.project, args.behavior, args.participants
    )
    with args.out.open("x") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    print(
        "Illustrative FD fences (runs, complete participants):", run_limit, person_limit
    )
