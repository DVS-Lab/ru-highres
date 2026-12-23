"""Separate task similarity, level repeatability and regional feedback amplitudes."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import t

from continuous import controls, slope, targets
from estimates import eligibility, grid_rois
from feat_queue import save_table
from feedback import TASKS, check
from pilot import SOURCES
from reliability import correlation
from visual_checks import PEAK
from visual_control import publish, trial_rows

LEVELS = np.arange(1, 5)
OFF = ~np.eye(4, dtype=bool)


def similarities(a, b):
    check(a.shape == b.shape and a.ndim == 2 and len(a) == 4, "Expected four maps")
    return np.array([[correlation(x, y) for y in b] for x in a])


def design_noise(weights):
    """Expected error correlations under unit white noise; no BOLD input."""
    cov = sum(w @ w.T for w in weights)
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def contrasts(a, b):
    """Two tasks; each has two independent run estimates of four levels."""
    pooled = [x.mean(axis=0) for x in (a, b)]
    shared = similarities(*pooled).mean()
    # Only early vs late. With alternating runs the cross-task gaps are 1 and 3.
    separate = (similarities(a[0], b[1]).mean() + similarities(b[0], a[1]).mean()) / 2
    result = {"pooled_across": shared, "independent_across": separate}
    for task, pair, mean in zip(TASKS, (a, b), pooled, strict=True):
        held = similarities(*pair)
        diag = np.diag(held)
        off = held[OFF].mean()
        within = similarities(mean, mean)[OFF].mean()
        result.update(
            {
                f"pooled_{task}": within - shared,
                f"independent_{task}": off - separate,
                f"match_advantage_{task}": diag.mean() - off,
                f"diagonal_trend_{task}": correlation(diag, LEVELS),
                **{f"match_{task}_{k}": r for k, r in enumerate(diag, 1)},
            }
        )
    for name in ("pooled", "independent", "diagonal_trend"):
        result[name + "_difference"] = result[name + "_affective"] - result[name + "_informative"]
    result["independent_average"] = (
        result["independent_affective"] + result["independent_informative"]
    ) / 2
    return result


def validate_projection(weights, partial, reference, rounding):
    # Half a float32 ULP per saved residual, propagated through the linear fit.
    error = np.abs(weights @ partial - reference)
    bound = np.abs(weights) @ rounding
    check(np.all(error <= bound + 1e-8), "Projection differs beyond residual rounding")


def run_model(path, audit, task, run, rows, grid, joint):
    key = f"{task}_{run}"
    design = pd.read_csv(audit / f"{key}_lsa.tsv", sep="\t")
    n = len(rows)
    check(
        design.columns[:n].tolist() == [f"outcome_{k}" for k in rows.trial]
        and design.columns[n] == "decisions"
        and len(design) == 326,
        "Design order mismatch",
    )
    fb = design.iloc[:, :n].to_numpy()
    nuisance = design.iloc[:, n:].to_numpy()
    code = rows.legacy_level.to_numpy()[:, None] == LEVELS
    check(code.any(axis=0).all() and code.sum() == n, "Unidentified level")
    x = np.column_stack([fb @ code, nuisance])
    w = np.linalg.pinv(x, rcond=1e-10)[:4]
    np.testing.assert_allclose(w @ x, np.eye(4, x.shape[1]), atol=1e-7)
    # Reconstruct Y conditional on nuisance from the joint fit. The omitted
    # component is in the nuisance span of every refit below.
    resid = np.load(path / f"{key}_residuals.npy")
    check(resid.dtype == np.float32, "Unexpected residual storage")
    rounding = np.spacing(np.abs(resid)).astype(float) / 2
    partial = resid + x[:, :4] @ joint
    validate_projection(w, partial, joint, rounding)
    lsa = np.load(audit / f"{key}_lsa_betas.npy")
    inv = np.linalg.pinv(design.to_numpy(), rcond=1e-10)[:n]
    validate_projection(inv, partial, lsa, rounding)
    regions = grid_rois(grid)
    means = np.column_stack([partial[:, grid[r]].mean(axis=1) for r in regions])
    # Compare a one-second, delivered-outcome parametric GLM with historical levels.
    names = (
        ["points", "surprise_bits"]
        if task == "affective"
        else ["legacy_level", "surprise_bits", "shift_pp"]
    )
    outcomes = []
    for name in names:
        p = rows[name].to_numpy(float)
        check(p.std() > 1e-10, "Constant modulator")
        z = (p - p.mean()) / p.std()
        for adjusted in (False, True):
            c = controls(rows, name, "feedback", adjusted)
            other = np.column_stack([nuisance, fb @ c])
            beta, info = slope(fb @ z, other, means)
            for i, roi in enumerate(regions):
                outcomes.append(
                    dict(
                        task=task,
                        run=run,
                        scan=int(rows.scan.iloc[0]),
                        target=name,
                        adjusted=adjusted,
                        roi=roi,
                        **info,
                        peak_per_sd=beta[i] * PEAK if beta is not None else np.nan,
                    )
                )
    return outcomes, w, code.sum(axis=0)


def film_trials(folder, task, table, nvox):
    """Yield the checked event rows and unsmoothed ROI trial maps in run order."""
    for i in [1, 2]:
        f = folder / f"{task}_{i}.feat"
        rows = table[table.run == i]
        mark = json.loads((f / "checked.json").read_text())
        check(
            (mark["subject"], mark["task"], mark["run"], mark["trials"], mark["scan"])
            == (folder.name, task, i, len(rows), rows.scan.iloc[0]),
            "FEAT marker mismatch",
        )
        trial_rows(f / "trials.tsv", rows)
        data = np.load(f / "roi_psc.npy")
        check(data.shape == (len(rows), nvox) and np.isfinite(data).all(), "Invalid FEAT input")
        yield rows, data


def film_levels(folder, task, table, nvox):
    result = []
    for rows, data in film_trials(folder, task, table, nvox):
        result.append([data[rows.legacy_level == k].mean(axis=0) for k in LEVELS])
    return np.stack(result)


def analyze(batch, sub, method, out):
    src = batch / "first-level/results" / sub
    audit = batch / "first-level/reliability" / sub
    maps = []
    diagnostics = []
    results = []
    with np.load(src / "grid.npz") as grid:
        for task in TASKS:
            table = targets(batch, sub, task)
            if method == "film":
                pair = film_levels(batch / "feat-lsa" / sub, task, table, len(grid["indices"]))
            else:
                pair = np.load(src / f"{task}_conditions.npy")
                weights = []
                counts = []
                for run in (1, 2):
                    rows = table[table.run == run]
                    records, w, n = run_model(src, audit, task, run, rows, grid, pair[run - 1])
                    results.extend(records)
                    weights.append(w)
                    counts.append(n)
                noise = design_noise(weights)
                diagnostics.append(
                    dict(
                        task=task,
                        noise_within=noise[OFF].mean(),
                        **{
                            f"n_{i + 1}_{k + 1}": x
                            for i, nums in enumerate(counts)
                            for k, x in enumerate(nums)
                        },
                    )
                )
            check(
                pair.shape == (2, 4, len(grid["indices"])) and np.isfinite(pair).all(),
                "Invalid maps",
            )
            maps.append(pair)
        rsa = [
            dict(subject=sub, method=method, roi=r, **contrasts(*(m[:, :, grid[r]] for m in maps)))
            for r in grid_rois(grid)
        ]
    save_table(out / "rsa.tsv", pd.DataFrame(rsa))
    if results:
        save_table(out / "amplitudes.tsv", pd.DataFrame(results).assign(subject=sub))
        save_table(out / "design.tsv", pd.DataFrame(diagnostics).assign(subject=sub))


def summarize(wide, keys, fields):
    long = wide.melt(
        id_vars=keys + ["subject"], value_vars=fields, var_name="metric", value_name="value"
    )
    check(not long.duplicated(keys + ["subject", "metric"]).any(), "Duplicate observations")
    summary = long.groupby(keys + ["metric"]).value.agg(["count", "mean", "sem"]).reset_index()
    width = t.ppf(0.975, summary["count"] - 1) * summary["sem"]
    return summary.assign(low=summary["mean"] - width, high=summary["mean"] + width)


def aggregate(root, files):
    rsa = pd.concat([pd.read_csv(p / "rsa.tsv", sep="\t") for p in files], ignore_index=True)
    save_table(root / "rsa.tsv", rsa)
    fields = list(rsa.columns.drop(["subject", "method", "roi"]))
    save_table(root / "rsa_summary.tsv", summarize(rsa, ["method", "roi"], fields))
    # Direct ROI interactions, paired by participant and estimation method.
    contrasts = []
    for metric in ("independent_difference", "diagonal_trend_difference"):
        levels = rsa.pivot(index=["method", "subject"], columns="roi", values=metric)
        levels = levels.reindex(columns=list(SOURCES))
        contrasts.append(
            pd.DataFrame(
                {
                    "ventral_minus_dorsal": levels.ventral - levels.dorsal,
                    "anterior_minus_posterior": levels.anterior - levels.posterior,
                    "striatum_minus_hippocampus": (
                        levels.ventral + levels.dorsal - levels.anterior - levels.posterior
                    )
                    / 2,
                }
            )
            .reset_index()
            .assign(contrast=metric)
        )
    save_table(root / "interactions.tsv", pd.concat(contrasts, ignore_index=True))
    for name in ("amplitudes", "design"):
        rows = [pd.read_csv(p / f"{name}.tsv", sep="\t") for p in files if p.name == "joint"]
        if not rows:
            continue
        values = pd.concat(rows, ignore_index=True)
        save_table(root / f"{name}.tsv", values)
        if name == "amplitudes":
            keys = ["task", "target", "adjusted", "roi"]
            paired = values.pivot(index=keys + ["subject"], columns="run", values="peak_per_sd")
            paired = paired.assign(average=(paired[1] + paired[2]) / 2).reset_index()
            save_table(root / "amplitude_summary.tsv", summarize(paired, keys, ["average"]))


def follow(batch, watch):
    root = batch / "regional"
    root.mkdir(mode=0o700, exist_ok=True)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Cohort mismatch")
    failed = set()
    deadline = time.monotonic() + 96 * 3600
    with (root / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = (batch / "feat-lsa/logs/cohort.exit").exists() or time.monotonic() >= deadline
            files = []
            for sub in subjects:
                if not (batch / "first-level/reliability" / sub / "audit.json").is_file():
                    continue
                if eligibility(batch / "jobs" / sub) != "ready":
                    continue
                for method in ["joint", "film"]:
                    if (sub, method) in failed:
                        continue
                    if method == "film" and not all(
                        (batch / "feat-lsa" / sub / f"{task}_{r}.feat/checked.json").is_file()
                        for task in TASKS
                        for r in [1, 2]
                    ):
                        continue
                    dest = root / sub / method
                    try:
                        if not dest.exists():
                            print(time.ctime(), sub, method, flush=True)
                            dest.parent.mkdir(exist_ok=True)
                            publish(dest, analyze, batch, sub, method)
                        files.append(dest)
                    except Exception:
                        traceback.print_exc()
                        failed.add((sub, method))
            if files:
                aggregate(root, files)
            if ended or not watch:
                print(time.ctime(), "finished", len(files), failed, flush=True)
                return int(bool(failed))
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--watch", action="store_true")
    raise SystemExit(follow(**vars(parser.parse_args())))
