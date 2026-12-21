"""Run-held-out pupil prediction from trialwise feedback responses."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from paired import check, history, match, pair
from pilot import SOURCES, predict


def folds(data, features, target):
    order = data.trial / 40
    # Normalize pupil baseline across different recording scales within each run.
    baseline = data.baseline / data.groupby("run").baseline.transform("median")
    controls = [order, order**2, data.latency, data.fd, data.exposure, baseline, data[target]]
    controls.extend((data.deck == d) for d in (1, 2, 3))
    if target == "shift_pp":
        controls.extend((data.outcome == k) for k in "DKXZ")
    x = np.column_stack(controls)
    y = data.pupil.to_numpy()
    check(np.isfinite(x).all() and np.isfinite(y).all(), "Missing covariates")
    output = []
    for run in (1, 2):
        test = data.run.eq(run).to_numpy()
        train = ~test
        check(min(sum(test), sum(train)) >= 20, "Insufficient matched trials")
        residual = y - predict(x[train], x, y[train])
        cleaned = features - predict(x[train], x, features[train])
        extra = predict(cleaned[train], cleaned[test], residual[train])
        base = float(np.mean(residual[test] ** 2))
        full = float(np.mean((residual[test] - extra) ** 2))
        output.append(
            dict(
                test_run=run,
                n=int(test.sum()),
                baseline_mse=base,
                augmented_mse=full,
                delta_mse=base - full,
            )
        )
    return output


def evaluate(rows, events, betas, grid, target):
    check(
        betas.ndim == 2 and len(events) == len(betas) and np.isfinite(betas).all(), "Invalid betas"
    )
    check(events.task.eq(rows.task.iloc[0]).all(), "Wrong task")
    cols = ["run", "trial", "deck", "outcome", "choice_onset", "onset", "fd"]
    joined = match(rows, events[cols].assign(beta_row=np.arange(len(events))))
    data = joined[joined.usable].copy()
    report = {}
    for name in SOURCES:
        mask = grid[name]
        check(
            mask.dtype == bool and mask.shape == (betas.shape[1],) and mask.sum() > 1, "Invalid ROI"
        )
        x = betas[data.beta_row.to_numpy()][:, mask]
        mean = x.mean(axis=1, keepdims=True)
        report[name] = dict(
            voxels=x.shape[1], mean=folds(data, mean, target), pattern=folds(data, x - mean, target)
        )
    return report, data


def run(folder, aligned, betas, out):
    check((betas / "qc.json").is_file(), "Incomplete beta analysis")
    out.mkdir(mode=0o700)
    results = {}
    for task, target in [("affective", "points"), ("informative", "shift_pp")]:
        full = history(folder, task)
        rows = pd.concat([pair(full, aligned, f"{folder.name}_{task[:3]}_{i}") for i in (1, 2)])
        events = pd.read_csv(betas / f"{task}_events.tsv", sep="\t", dtype={"outcome": str})
        values = np.load(betas / f"{task}_betas.npy", allow_pickle=False)
        with np.load(betas / "grid.npz", allow_pickle=False) as grid:
            results[task], matched = evaluate(rows, events, values, grid, target)
        matched.to_csv(out / f"{task}_paired.tsv", sep="\t", index=False, na_rep="n/a")
    (out / "scores.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "aligned", "betas", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
