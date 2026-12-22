"""Match ventral striatum cross-task summaries across OLS and checked FILM fits."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from continuous import targets
from cross_task import ACT, DIRECTIONS, ICT, INFO, METRICS, labels, score_ids
from estimates import eligibility, grid_rois
from feat_queue import save_table
from feedback import check
from transfer_qc import screening


def ols(batch, sub):
    job = batch / "jobs" / sub
    check(eligibility(job) == "ready", "Not released")
    root = batch / "first-level"
    audit = root / "reliability" / sub
    check((audit / "audit.json").exists(), "Missing reliability audit")
    with np.load(root / "results" / sub / "grid.npz") as grid:
        check("ventral" in grid_rois(grid), "Ventral ROI not eligible")
        ids = np.flatnonzero(grid["ventral"])
        nvox = len(grid["indices"])
    patterns, outcomes = {}, {}
    for task in (ACT, ICT):
        hits = targets(batch, sub, task)
        for i in (1, 2):
            rows = hits[hits.run == i]
            prefix = f"{task}_{i}"
            diag = pd.read_csv(audit / f"{prefix}_diagnostics.tsv", sep="\t")
            check(
                np.array_equal(rows.trial, diag.trial)
                and np.allclose(rows.onset, diag.onset, atol=1e-5, rtol=0),
                "Mismatched trials",
            )
            x = np.load(audit / f"{prefix}_lsa_betas.npy")
            check(x.shape == (len(rows), nvox) and np.isfinite(x).all(), "Invalid trial estimates")
            patterns[task, i] = x.T
            outcomes[task, i] = labels(rows, task)
    return score_ids(patterns, outcomes, ids[None])[0].mean(axis=1)


def film(batch, sub):
    folder = batch / "cross-task" / sub / "transfer"
    record = json.loads((folder / "audit.json").read_text())
    check(record["subject"] == sub and "ventral" in record["regions"], "Wrong transfer audit")
    frame = pd.read_csv(folder / "roi_folds.tsv", sep="\t")
    frame = frame[frame.roi == "ventral"]
    check(
        len(frame) == 16
        and (frame.subject == sub).all()
        and (frame.train_scan != frame.test_scan).all(),
        "Incomplete or overlapping folds",
    )
    expected = pd.MultiIndex.from_tuples(
        [(a, b, name, i, j) for a, b in DIRECTIONS for name in INFO for i in [1, 2] for j in [1, 2]]
    )
    ordered = frame.set_index(["train_task", "test_task", "information", "train_run", "test_run"])
    x = ordered.reindex(expected)[list(METRICS)].to_numpy()
    check(np.isfinite(x).all(), "Incorrect transfer fold labels")
    return x.reshape(2, 2, 4, 2).mean(axis=2)


def summarize(values, method, sample):
    """Use one score per participant. All contrasts are paired before taking a mean."""
    n = len(values)
    check(values.shape == (n, 2, 2, 2) and n >= 3, "Unexpected score dimensions")
    rows = []
    for i, direction in enumerate([ACT, ICT, "both"]):
        x = values[:, i] if i < 2 else values.mean(axis=1)
        for j, target in enumerate([*INFO, "programmed_minus_shift"]):
            y = x[:, j] if j < 2 else x[:, 0] - x[:, 1]
            for k, metric in enumerate(METRICS):
                chance = 0.5 if metric == "auc" and j < 2 else 0
                s = y[:, k]
                mean = s.mean()
                width = t.ppf(0.975, n - 1) * s.std(ddof=1) / np.sqrt(n)
                rows.append(
                    dict(
                        method=method,
                        sample=sample,
                        n=n,
                        train_task=direction,
                        information=target,
                        metric=metric,
                        mean=mean,
                        low=mean - width,
                        high=mean + width,
                        above_reference=(s > chance).sum(),
                    )
                )
    return pd.DataFrame(rows)


def report(batch, out, interim):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Wrong cohort")
    screen = screening(batch, subjects)
    available = [s for s in subjects if (batch / "cross-task" / s / "transfer/audit.json").exists()]
    check(len(available) >= 3 and (interim or available == subjects), "Incomplete FILM cohort")
    results = []
    for name, method, ready in [("OLS", ols, subjects), ("FILM", film, available)]:
        values = {s: method(batch, s) for s in ready}
        samples = {"available": ready}
        if name == "OLS" and ready != available:
            samples["matched_film"] = available
        if ready == subjects:
            samples["lower_motion"] = screen.loc[screen.lower_motion, "subject"].tolist()
            samples["all_regions"] = screen.loc[screen.all_regions, "subject"].tolist()
        for sample, keep in samples.items():
            results.append(summarize(np.stack([values[s] for s in keep]), name, sample))
    check(not out.exists(), "Use a fresh summary path")
    save_table(out, pd.concat(results, ignore_index=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--interim", action="store_true")
    report(**vars(parser.parse_args()))
