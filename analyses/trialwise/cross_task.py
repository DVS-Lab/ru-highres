"""Bidirectional reward transfer between tasks, using unsmoothed FILM trial maps."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from estimates import grid_rois, roi_policy
from feat_queue import save_table
from feedback import check
from information_levels import add_frequency
from searchlight import (
    RADIUS_MM,
    follow,
    label_set,
    load_runs,
    local_patterns,
    neighborhoods,
    offsets,
    predict,
)

ACT, ICT = "affective", "informative"
INFO = ("programmed", "shift_pp")
DIRECTIONS = ((ACT, ICT), (ICT, ACT))
FOLDS = tuple(product((1, 2), repeat=2))
METRICS = ("r", "auc")
KEYS = ["roi", "train_task", "test_task", "information"]


@dataclass
class Labels:
    y: np.ndarray
    project: np.ndarray
    high: np.ndarray
    audit: dict

    def training(self):
        # The secondary high/low model is a separate unadjusted binary ridge fit.
        binary = self.high - self.high.mean(axis=0)
        return np.column_stack([self.y, binary])


def labels(rows, task):
    names = ("points",) if task == ACT else INFO
    y, ps, retained = label_set(rows, task, names)
    if task == ACT:
        thresholds = [2.5]
    else:
        rows = add_frequency(rows)
        thresholds = [0.25, float(rows.shift_pp.median())]
    high = rows[list(names)].to_numpy() > thresholds
    check(np.all(high.any(axis=0) & ~high.all(axis=0)), "Missing high or low class")
    audit = dict(
        scan=int(rows.scan.iloc[0]),
        trials=len(rows),
        retained=retained,
        high_above=dict(zip(names, thresholds, strict=True)),
        high_counts=dict(zip(names, high.sum(axis=0).tolist(), strict=True)),
    )
    return Labels(y, ps, high, audit)


def auc(scores, high):
    """Mann-Whitney AUC with average ranks for tied predictions."""
    n = high.sum(axis=0)
    ranks = rankdata(scores, axis=1, method="average")
    return ((ranks * high).sum(axis=1) - n * (n + 1) / 2) / (n * (len(high) - n))


def partial_r(predictions, y, project):
    """Broadcast a single point target against each letter target, in either direction."""
    adjusted = project[None] @ predictions.transpose(0, 2, 1)[..., None]
    adjusted = adjusted[..., 0].transpose(0, 2, 1)
    norm = np.linalg.norm(adjusted, axis=1)
    check((norm > 0).all(), "Constant prediction")
    return (adjusted * y).sum(axis=1) / norm


def evaluate(predictions, test):
    continuous, binary = np.split(predictions, 2, axis=2)
    r = partial_r(continuous, test.y, test.project)
    return np.stack([r, auc(binary, test.high)], axis=-1)


def decode(blocks, outcomes, counts):
    """Batch x direction x (train, test) run pair x information target x metric."""
    result = np.empty((len(counts), 2, 4, 2, 2))
    for d, (source, target) in enumerate(DIRECTIONS):
        both = np.concatenate([blocks[target, j] for j in (1, 2)], axis=1)
        cut = blocks[target, 1].shape[1]
        for i in (1, 2):
            fit = outcomes[source, i].training()
            pred = predict(blocks[source, i], both, fit, counts)
            for j, part in enumerate(np.split(pred, [cut], axis=1), 1):
                result[:, d, FOLDS.index((i, j))] = evaluate(part, outcomes[target, j])
    check(np.isfinite(result).all(), "Invalid cross-task scores")
    return result


def score_ids(patterns, outcomes, ids):
    blocks = {key: local_patterns(x, ids) for key, x in patterns.items()}
    return decode(blocks, outcomes, (ids >= 0).sum(axis=1))


def roi_scores(batch, sub, patterns, outcomes, mask, affine):
    """Train on the ROI itself, independently of searchlight results."""
    policy = roi_policy(batch / "jobs" / sub)
    lookup = np.full(mask.shape, -1, dtype=np.int32)
    lookup[mask] = np.arange(mask.sum())
    records = []
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        check(
            tuple(grid["shape"]) == mask.shape and np.allclose(affine, grid["affine"]),
            "ROI grid mismatch",
        )
        regions = grid_rois(grid)
        check(regions == policy["included"], "Wrong ROI release")
        indices = lookup[tuple(grid["indices"].T)]
        check((indices >= 0).all(), "Unsupported ROI voxel")
        for (task, run), x in patterns.items():
            path = batch / "feat-lsa" / sub / f"{task}_{run}.feat" / "roi_psc.npy"
            np.testing.assert_allclose(x[indices].T, np.load(path), rtol=1e-5, atol=1e-6)
        for roi in regions:
            ids = indices[grid[roi]]
            scores = score_ids(patterns, outcomes, ids[None])[0]
            for d, (source, target) in enumerate(DIRECTIONS):
                for f, (i, j) in enumerate(FOLDS):
                    for k, name in enumerate(INFO):
                        r, area = scores[d, f, k]
                        records.append(
                            dict(
                                subject=sub,
                                roi=roi,
                                voxels=len(ids),
                                train_task=source,
                                test_task=target,
                                train_run=i,
                                test_run=j,
                                train_scan=outcomes[source, i].audit["scan"],
                                test_scan=outcomes[target, j].audit["scan"],
                                information=name,
                                r=r,
                                auc=area,
                            )
                        )
    return pd.DataFrame(records)


def search(patterns, outcomes, mask, affine, out):
    # Store only supported centers in memory, then materialize one image at a time.
    sizes = np.zeros(mask.shape, dtype=np.int16)
    scores = []
    for centers, ids in neighborhoods(mask, affine):
        sizes[tuple(centers.T)] = (ids >= 0).sum(axis=1)
        scores.append(score_ids(patterns, outcomes, ids).astype(np.float32))
    valid = sizes > 0
    check(valid.any(), "No valid centers")
    # neighborhoods yields supported centers in np.argwhere order.
    scores = np.concatenate(scores, axis=0)
    nib.save(nib.Nifti1Image(sizes, affine), out / "neighbors.nii.gz")
    data = np.full((*mask.shape, len(FOLDS)), np.nan, dtype=np.float32)
    for d, (source, target) in enumerate(DIRECTIONS):
        for k, name in enumerate(INFO):
            for m, metric in enumerate(METRICS):
                stem = f"{source}_to_{target}_{name}_{metric}"
                data[valid] = scores[:, d, :, k, m]
                nib.save(nib.Nifti1Image(data, affine), out / f"{stem}_folds.nii.gz")
                mean = data.mean(axis=3)
                nib.save(nib.Nifti1Image(mean, affine), out / f"{stem}_mean.nii.gz")
    return int(valid.sum())


def analyze(batch, sub, name, out):
    print(time.ctime(), sub, name, "loading", flush=True)
    patterns, events, mask, affine = load_runs(batch, sub, [ACT, ICT])
    outcomes = {key: labels(rows, key[0]) for key, rows in events.items()}
    runs = {f"{task}_{r}": v.audit for (task, r), v in outcomes.items()}
    check(sorted(v["scan"] for v in runs.values()) == [1, 2, 3, 4], "Overlapping runs")
    table = roi_scores(batch, sub, patterns, outcomes, mask, affine)
    save_table(out / "roi_folds.tsv", table)
    print(time.ctime(), sub, name, "checked ROIs; mapping", flush=True)
    centers = search(patterns, outcomes, mask, affine, out)
    audit = dict(
        subject=sub,
        runs=runs,
        train_test_pairs=FOLDS,
        radius_mm=RADIUS_MM,
        full_size=len(offsets(affine)),
        common=int(mask.sum()),
        centers=centers,
        regions=table.roi.unique().tolist(),
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print(time.ctime(), sub, name, centers, "complete", flush=True)


def aggregate(root, subjects):
    rows = []
    for sub in subjects:
        folder = root / sub / "transfer"
        if not (folder / "audit.json").is_file():
            continue
        frame = pd.read_csv(folder / "roi_folds.tsv", sep="\t")
        check(
            (frame.subject == sub).all() and (frame.train_scan != frame.test_scan).all(),
            "Wrong participant or overlapping runs",
        )
        rows.append(frame)
    if not rows:
        return
    folds = pd.concat(rows, ignore_index=True)
    keys = ["subject", *KEYS]
    check(
        not folds.duplicated(keys + ["train_run", "test_run"]).any()
        and (folds.groupby(keys).size() == len(FOLDS)).all()
        and folds[["train_run", "test_run"]].isin([1, 2]).to_numpy().all()
        and np.isfinite(folds[list(METRICS)].to_numpy()).all(),
        "Check transfer folds",
    )
    participants = folds.groupby(keys, as_index=False)[list(METRICS)].mean()
    summary = participants.groupby(KEYS).agg(
        n=("subject", "size"),
        mean_r=("r", "mean"),
        sem_r=("r", "sem"),
        mean_auc=("auc", "mean"),
        sem_auc=("auc", "sem"),
    )
    save_table(root / "roi_subjects.tsv", participants)
    save_table(root / "roi_summary.tsv", summary.reset_index())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    follow(**vars(args), analyses={"transfer": ((ACT, ICT), analyze)}, aggregate=aggregate)
    if args.watch:
        subjects = json.loads((args.batch / "participants.json").read_text())
        missing = [s for s in subjects if not (args.out / s / "transfer/audit.json").is_file()]
        check(not missing, f"Missing cross-task outputs: {missing}")
