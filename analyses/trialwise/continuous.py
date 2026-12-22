"""Cross-run reliability of continuous, trial-wise modulation maps."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd

from bonus_value import bonus_values
from estimates import eligibility, grid_rois
from feat_queue import save_table
from feedback import TASKS, check, trials
from pilot import SOURCES, responses, run_data
from reliability import correlation
from visual_control import publish, trial_rows

FEEDBACK = {
    "affective": ("points", "rpe", "surprise_bits", "update_bits"),
    "informative": ("surprise_bits", "update_bits", "shift_pp", "change_pp", "evsi_pp"),
}
DECISION = {"affective": "expected", "informative": "evsi_pp"}


def targets(batch, sub, task):
    src = batch / "first-level/results" / sub
    observed = pd.read_csv(src / f"{task}_events.tsv", sep="\t", dtype={"outcome": str})
    rows = trials(batch / "jobs" / sub / "pilot/input" / sub, task)
    hits = rows.dropna(subset=["outcome"]).reset_index(drop=True)
    if task == "informative":
        hits = hits.join(bonus_values(hits))
    check(
        np.array_equal(observed.beta_row, np.arange(len(hits)))
        and np.array_equal(observed.outcome, hits.outcome),
        "Misordered feedback",
    )
    for col in (
        "run",
        "trial",
        "deck",
        "rt",
        "exposure",
        "onset",
        "choice_onset",
        *FEEDBACK[task],
        DECISION[task],
    ):
        if col not in ("change_pp", "evsi_pp"):
            np.testing.assert_allclose(hits[col], observed[col], atol=1e-8, rtol=0)
    order = json.loads((batch / "first-level/order.json").read_text())[sub]
    check(
        sorted(order.values()) == [1, 2]
        and np.array_equal(observed.scan, order[task] + 2 * (hits.run - 1)),
        "Unexpected scan order",
    )
    return hits.assign(scan=observed.scan, fd=observed.fd, beta_row=observed.beta_row)


def controls(rows, target, stage, adjust):
    columns = [np.ones(len(rows))]
    if adjust:
        t = rows.trial.to_numpy() / 40
        columns.extend([t, t**2, rows.rt, rows.exposure])
        columns.extend(pd.get_dummies(rows.deck, drop_first=True).to_numpy().T)
        if stage == "feedback":
            columns.append(rows.fd)
            if target not in ("points", "evsi_pp"):
                columns.extend(pd.get_dummies(rows.outcome, drop_first=True).to_numpy().T)
    return np.column_stack(columns).astype(float)


def slope(x, nuisance, y):
    """Partial slope and diagnostics. Residualize the target in the space of the fit."""
    check(
        np.isfinite(x).all() and np.isfinite(nuisance).all() and np.isfinite(y).all(),
        "Nonfinite input",
    )
    weights, _, rank, _ = np.linalg.lstsq(nuisance, x, rcond=1e-10)
    residual = x - nuisance @ weights
    ss = np.sum((x - x.mean()) ** 2)
    rss = residual @ residual
    fraction = rss / ss if ss > 1e-16 else 0.0
    stats = dict(retained=fraction, df=len(x) - rank - 1)
    if fraction < 1e-8 or stats["df"] < 1:
        return None, stats
    return (residual / rss) @ y, stats


def decision_data(batch, sub, task, run, rows, grid):
    # Saturate the feedback response, then modulate decision boxcars only.
    mask = np.zeros(tuple(grid["shape"]), bool)
    mask[tuple(grid["indices"].T)] = True
    check(np.array_equal(np.argwhere(mask), grid["indices"]), "Unexpected voxel order")
    ref = nib.Nifti1Image(mask.astype(np.uint8), grid["affine"])
    func = batch / "jobs" / sub / "derivatives" / sub / "func"
    times, _, _, _, signal = run_data(func, f"{sub}_task-{task}_run-{run:02}", ref, mask)
    path = batch / "first-level/reliability" / sub / f"{task}_{run}_lsa.tsv"
    design = pd.read_csv(path, sep="\t")
    box = responses(times, rows.choice_onset, rows.rt)
    np.testing.assert_allclose(box.sum(axis=1), design.decisions, atol=1e-7)
    np.testing.assert_allclose(
        design.iloc[:, : len(rows)], responses(times, rows.onset, rows.duration), atol=1e-7
    )
    return signal, box, design.drop(columns="decisions").to_numpy()


def fit_pair(batch, sub, task, method, table, grid):
    fitted = {}
    stage = "decision" if method == "timeseries" else "feedback"
    names = [DECISION[task]] if stage == "decision" else FEEDBACK[task]
    for run in (1, 2):
        rows = table[table.run == run]
        key = f"{task}_{run}"
        if method == "timeseries":
            data, box, other = decision_data(batch, sub, task, run, rows, grid)
        else:
            if method == "film":
                feat = batch / "feat-lsa" / sub / f"{key}.feat"
                mark = json.loads((feat / "checked.json").read_text())
                check(
                    (mark["subject"], mark["task"], mark["run"], mark["trials"], mark["scan"])
                    == (sub, task, run, len(rows), rows.scan.iloc[0]),
                    "FEAT marker mismatch",
                )
                trial_rows(feat / "trials.tsv", rows)
                path = feat / "roi_psc.npy"
            else:
                path = batch / "first-level/reliability" / sub / f"{key}_lsa_betas.npy"
            data = np.load(path)
            check(data.shape == (len(rows), len(grid["indices"])), "PE alignment mismatch")
        for name in names:
            raw = rows[name].to_numpy(float)
            z = (raw - raw.mean()) / raw.std() if raw.std() > 1e-10 else np.zeros(len(raw))
            for adjust in (False, True):
                shared = controls(rows, name, stage, adjust)
                x = z
                if stage == "decision":
                    x = box @ z
                    shared = np.column_stack([other, box @ shared])
                beta, stats = slope(x, shared, data)
                stats.update(sd=raw.std(), trials=len(raw))
                fitted.setdefault((name, adjust), []).append((beta, stats))

    records = []
    for (name, adjust), pair in fitted.items():
        for region in grid_rois(grid):
            mask = grid[region]
            record = dict(
                subject=sub,
                task=task,
                stage=stage,
                method=method,
                target=name,
                adjusted=adjust,
                roi=region,
                voxels=int(mask.sum()),
                r=np.nan,
            )
            for i, (_, stats) in enumerate(pair, 1):
                record.update({f"{k}_{i}": v for k, v in stats.items()})
            if all(b is not None for b, _ in pair):
                left, right = [b[mask] for b, _ in pair]
                record.update(r=correlation(left, right), mean_1=left.mean(), mean_2=right.mean())
            record["status"] = "complete" if np.isfinite(record["r"]) else "undefined"
            records.append(record)
    return records


def analyze(batch, sub, task, kind, out):
    table = targets(batch, sub, task)
    methods = ("ols", "timeseries") if kind == "python" else ("film",)
    records = []
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        for method in methods:
            records.extend(fit_pair(batch, sub, task, method, table, grid))
    save_table(
        out / "predictors.tsv",
        table[
            ["run", "scan", "trial", "beta_row", *dict.fromkeys((*FEEDBACK[task], DECISION[task]))]
        ],
    )
    save_table(out / "scores.tsv", pd.DataFrame(records))


def collect(batch, subjects, failed):
    root = batch / "continuous"
    tables = []
    for sub in subjects:
        if not (batch / "first-level/reliability" / sub / "audit.json").exists():
            continue
        if eligibility(batch / "jobs" / sub) != "ready":
            continue
        for task in TASKS:
            for kind in ("python", "film"):
                item = (sub, task, kind)
                if item in failed:
                    continue
                if kind == "film" and not all(
                    (batch / "feat-lsa" / sub / f"{task}_{i}.feat/checked.json").is_file()
                    for i in (1, 2)
                ):
                    continue
                dest = root / sub / f"{task}_{kind}"
                try:
                    if not dest.exists():
                        print(time.ctime(), *item, flush=True)
                        dest.parent.mkdir(exist_ok=True)
                        publish(dest, analyze, batch, *item)
                    tables.append(pd.read_csv(dest / "scores.tsv", sep="\t"))
                except Exception:
                    traceback.print_exc()
                    failed.add(item)
    if tables:
        combined = pd.concat(tables, ignore_index=True)
        save_table(root / "scores.tsv", combined)
        keys = ["task", "stage", "method", "target", "adjusted"]
        regions = combined.groupby(keys + ["roi"]).r.agg(["count", "median", "min", "max"])
        save_table(root / "roi_summary.tsv", regions.reset_index())
        by_subject = combined.groupby(keys + ["subject"]).r.agg(["count", "median"])
        by_subject.loc[by_subject["count"] != len(SOURCES), "median"] = np.nan
        summary = by_subject.groupby(keys)["median"].agg(["count", "median", "min", "max"])
        save_table(root / "summary.tsv", summary.reset_index())
    return len(tables)


def follow(batch, watch):
    root = batch / "continuous"
    root.mkdir(mode=0o700, exist_ok=True)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Cohort mismatch")
    failed = set()
    deadline = time.monotonic() + 96 * 3600
    with (root / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = (batch / "feat-lsa/logs/cohort.exit").exists() or time.monotonic() >= deadline
            n = collect(batch, subjects, failed)
            if ended or not watch:
                print(time.ctime(), "finished", n, failed, flush=True)
                return int(bool(failed))
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--watch", action="store_true")
    raise SystemExit(follow(**vars(parser.parse_args())))
