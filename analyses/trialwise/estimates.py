"""Estimate run-independent feedback patterns from QC-passed padded derivatives."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from feedback import TASKS, check, trials
from pilot import SOURCES, common_rois, lss, one, regressors_for_run, run_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pupil"))
from evidence import score_letters  # noqa: E402


def roi_policy(job):
    """Only coverage reviews can be cleared, and only for independently passing ROIs."""
    state = json.loads((job / "status.json").read_text())
    report = json.loads((job / "coverage.json").read_text())
    coverage = report["common_t1w"]
    check(
        state["step"] == "complete"
        and state["coverage"] == coverage
        and set(coverage) == {*SOURCES, "accumbens"}
        and all(0 <= v <= 1 for v in coverage.values()),
        "Check ROI coverage",
    )
    excluded = sorted(k for k, v in coverage.items() if v < 0.8)
    check(
        sorted(state["review"]) == sorted(report["review"]) == excluded
        and set(excluded) < set(SOURCES),
        "Review is not limited to a subset of study ROIs",
    )
    return dict(
        subject=job.name,
        threshold=0.8,
        coverage=coverage,
        included=[r for r in SOURCES if r not in excluded],
        excluded=excluded,
    )


def grid_rois(grid):
    """Old grids must have all regions. New grids explicitly record omissions."""
    excluded = set(grid["excluded"].tolist()) if "excluded" in grid else set()
    regions = [r for r in SOURCES if r not in excluded]
    check(
        excluded < set(SOURCES) and all((r in grid) == (r in regions) for r in SOURCES),
        "Unexpected ROI grid",
    )
    return regions


def eligibility(job):
    state = json.loads((job / "status.json").read_text())
    if state["step"] == "failed":
        return "failed"
    if state["step"] != "complete":
        return "waiting"
    coverage = json.loads((job / "coverage.json").read_text())
    manifest = job / "roi_eligibility.json"
    if not manifest.exists() and (state["review"] or coverage["review"]):
        return "review"
    policy = roi_policy(job)
    if manifest.exists():
        check(json.loads(manifest.read_text()) == policy, "Stale ROI policy")
    check((job / "logs/pilot.exit").read_text().strip() == "0", "Preprocessing failed")
    runs = json.loads((job / "checks.json").read_text())["runs"]
    expected = {f"task-{task}_run-{run:02}" for task in TASKS for run in (1, 2)}
    check(
        set(runs) == expected and all(r["volumes_per_space"] == 326 for r in runs.values()),
        "Incomplete fieldmap or volume checks",
    )
    check(len(list(job.glob("work/padding-audit/*"))) == 4, "Missing padding records")
    return "ready"


def conditions(events, times, confounds, signal):
    """Jointly estimate the four historical feedback levels within a single run."""
    regressors, shared = regressors_for_run(events, times, confounds)
    labels = events.loc[events.outcome.notna(), "legacy_level"].to_numpy()
    coding = labels[:, None] == np.arange(1, 5)
    check(coding.any(axis=0).all() and coding.sum() == len(labels), "Missing or invalid level")
    nuisance = np.column_stack(shared)
    design = np.column_stack([nuisance, regressors @ coding])
    beta, _, rank, _ = np.linalg.lstsq(design, signal, rcond=1e-10)
    check(rank == np.linalg.matrix_rank(nuisance) + 4 and rank < len(times), "Non-estimable level")
    residual = signal - design @ beta
    check(np.isfinite(beta).all() and np.isfinite(residual).all(), "Invalid condition fit")
    return (
        beta[-4:],
        residual,
        dict(
            rank=int(rank), residual_df=int(len(times) - rank), counts=coding.sum(axis=0).tolist()
        ),
    )


def estimate(job, refs, order, out):
    check(eligibility(job) == "ready", "Not QC passed")
    check(set(order) == set(TASKS) and sorted(order.values()) == [1, 2], "Invalid task order")
    subj = job.name
    participant = job / "derivatives" / subj
    policy = roi_policy(job)
    stems = {(task, run): f"{subj}_task-{task}_run-{run:02}" for task in TASKS for run in (1, 2)}
    ref, regions = common_rois(
        participant,
        list(stems.values()),
        refs,
        one(refs, "*HOSPA*.nii.gz"),
        one(refs, "*xfm.h5"),
        included=policy["included"],
    )
    union = np.logical_or.reduce(list(regions.values()))
    selected = {k: v[union] for k, v in regions.items()}
    np.savez_compressed(
        out / "grid.npz",
        indices=np.argwhere(union),
        affine=ref.affine,
        shape=ref.shape,
        excluded=np.asarray(policy["excluded"], dtype=str),
        **selected,
    )
    report = dict(common_voxels={k: int(v.sum()) for k, v in selected.items()}, runs={})
    for task in TASKS:
        rows = trials(job / "pilot/input" / subj, task)
        if task == "informative":
            hit = rows.outcome.notna()
            rows.loc[hit, "shift_pp"] = score_letters(rows[hit])
        tables = []
        blocks = []
        rsa = []
        for run in (1, 2):
            stem = stems[task, run]
            events = rows[rows.run == run].copy()
            events["scan"] = order[task] + 2 * (run - 1)
            times, conf, fd, names, signal = run_data(participant / "func", stem, ref, union)
            trials_beta, ls_stats = lss(events, times, conf, signal)
            level_beta, residual, stats = conditions(events, times, conf, signal)
            observed = events.dropna(subset=["outcome"]).copy()
            observed["fd"] = [fd[(times >= t) & (times < t + 8)].mean() for t in observed.onset]
            check(
                len(trials_beta) == len(observed) and np.isfinite(observed.fd).all(),
                "Trial mismatch",
            )
            blocks.append(trials_beta)
            tables.append(observed)
            rsa.append(level_beta)
            key = f"{task}_{run}"
            np.save(out / f"{key}_residuals.npy", residual.astype(np.float32), allow_pickle=False)
            report["runs"][key] = dict(
                scan=int(events.scan.iloc[0]),
                start=float(times[0]),
                confounds=names,
                mean_fd=float(fd.mean()),
                frames_over_half_mm=int(sum(fd > 0.5)),
                trials=len(observed),
                lss=ls_stats,
                rsa=stats,
            )
        data = pd.concat(tables, ignore_index=True)
        data.insert(0, "beta_row", np.arange(len(data)))
        data.to_csv(out / f"{task}_events.tsv", sep="\t", na_rep="n/a", index=False)
        np.save(out / f"{task}_betas.npy", np.vstack(blocks), allow_pickle=False)
        np.save(out / f"{task}_conditions.npy", np.stack(rsa), allow_pickle=False)
    (out / "qc.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def publish(batch, subject):
    root = batch / "first-level"
    order = json.loads((root / "order.json").read_text())[subject]
    dest = root / "results" / subject
    check(not dest.exists(), "Already estimated")
    with tempfile.TemporaryDirectory(dir=root / "scratch") as temp:
        staged = Path(temp) / "fit"
        staged.mkdir(mode=0o700)
        estimate(batch / "jobs" / subject, batch / "refs", order, staged)
        staged.rename(dest)


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("subject")
    publish(**vars(parser.parse_args()))
