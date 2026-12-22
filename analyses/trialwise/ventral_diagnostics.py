"""Check whether ventral transfer differs in target sensitivity or repeatability."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import t

from continuous import targets
from cross_task import ACT, ICT, INFO, Labels, decode, evaluate, labels
from estimates import eligibility, grid_rois
from feat_queue import save_table
from feedback import check
from information_levels import add_frequency
from reliability import correlation
from searchlight import local_patterns, predict
from transfer_qc import screening
from visual_control import ready, trial_rows


def variants(rows):
    """Hold out the same trials and voxels; vary only the informative-task design."""
    base = labels(rows, ICT)
    raw = add_frequency(rows)[list(INFO)].to_numpy(float)
    centered = raw - raw.mean(axis=0)
    shared = np.column_stack(
        [
            np.ones(len(rows)),
            rows.rt,
            rows.fd,
            pd.get_dummies(rows.deck, drop_first=True),
            pd.get_dummies(rows.outcome, drop_first=True),
        ]
    )
    light = np.eye(len(rows)) - shared @ np.linalg.pinv(shared, rcond=1e-10)
    # Remove the other normalized, already residualized target from each projector.
    other = base.y[:, ::-1].T
    partial = base.project - other[:, :, None] * other[:, None, :]
    fits = {}
    for name, project in [
        ("standard", base.project),
        ("no_time_exposure", np.stack([light, light])),
        ("conditional", partial),
    ]:
        residual = np.column_stack([p @ y for p, y in zip(project, raw.T, strict=True)])
        fraction = (residual**2).sum(axis=0) / (centered**2).sum(axis=0)
        check(np.all(fraction > 1e-6), "Insufficient residual variation")
        unit = residual / np.linalg.norm(residual, axis=0)
        if name == "standard":
            np.testing.assert_allclose(unit, base.y, atol=1e-10)
            np.testing.assert_allclose(fraction, [base.audit["retained"][k] for k in INFO])
        fit = base if name == "standard" else Labels(unit, project, base.high, base.audit)
        fits[name] = (fit, fraction)
    return fits


def within(blocks, fits, count):
    """Two held-out informative folds plus spatial repeatability of each slope map."""
    slopes, binary, scores = [], [], []
    for i, j in [(1, 2), (2, 1)]:
        a, b = blocks[ICT, i], blocks[ICT, j]
        train = fits[ICT, i]
        pred = predict(a, b, train.training(), count)
        scores.append(evaluate(pred, fits[ICT, j])[0])
        # Spatial correlations are invariant to dividing each slope vector by its norm.
        slopes.append(train.y.T @ a[0])
        binary.append((train.high - train.high.mean(axis=0)).T @ a[0])

    def repeat(pair):
        return np.array([correlation(x, y) for x, y in zip(*pair, strict=True)])

    return np.mean(scores, axis=0), repeat(slopes), repeat(binary)


def measure(patterns, rows):
    ids = np.arange(patterns[ICT, 1].shape[1])[None]
    blocks = {k: local_patterns(x.T, ids) for k, x in patterns.items()}
    count = np.array([blocks[ICT, 1].shape[-1]])
    info = {i: variants(rows[ICT, i]) for i in (1, 2)}
    fits = {(ACT, i): labels(rows[ACT, i], ACT) for i in (1, 2)}
    results = []
    for name in info[1]:
        for i in (1, 2):
            fits[ICT, i] = info[i][name][0]
        held, repeat, binary = within(blocks, fits, count)
        transfer = decode(blocks, fits, count)[0].mean(axis=(0, 1))
        metrics = dict(
            retained=np.mean([info[i][name][1] for i in (1, 2)], axis=0),
            slope_r=repeat,
            within_r=held[:, 0],
            transfer_r=transfer[:, 0],
        )
        if name == "standard":
            metrics.update(binary_map_r=binary, within_auc=held[:, 1], transfer_auc=transfer[:, 1])
        for metric, (p, u) in metrics.items():
            check(np.isfinite([p, u]).all(), "Invalid ventral diagnostic")
            results.append(
                dict(model=name, metric=metric, programmed=p, shift_pp=u, difference=p - u)
            )
    run_info = []
    for i in (1, 2):
        base, retained = info[i]["standard"]
        raw = add_frequency(rows[ICT, i])
        run_info.append(
            dict(
                run=i,
                trials=len(raw),
                programmed=retained[0],
                shift_pp=retained[1],
                raw_r=raw.programmed.corr(raw.shift_pp),
                adjusted_r=correlation(*base.y.T),
                binary_r=correlation(*base.high.T),
            )
        )
    return pd.DataFrame(results), pd.DataFrame(run_info)


def subject(batch, sub, method):
    check(eligibility(batch / "jobs" / sub) == "ready", "Not released")
    first = batch / "first-level"
    audit = first / "reliability" / sub
    check((audit / "audit.json").is_file(), "Missing first-level audit")
    with np.load(first / "results" / sub / "grid.npz") as grid:
        check("ventral" in grid_rois(grid), "Ventral coverage hold")
        mask = grid["ventral"]
        check(mask.shape == (len(grid["indices"]),) and mask.any(), "Bad grid")
    patterns, events = {}, {}
    for task in (ACT, ICT):
        table = targets(batch, sub, task)
        for run in (1, 2):
            key = f"{task}_{run}"
            rows = table[table.run == run]
            if method == "FILM":
                folder = batch / "feat-lsa" / sub / f"{key}.feat"
                mark = json.loads((folder / "checked.json").read_text())
                check(
                    (mark["subject"], mark["task"], mark["run"], mark["trials"], mark["scan"])
                    == (sub, task, run, len(rows), rows.scan.iloc[0]),
                    "Wrong FEAT marker",
                )
                trial_rows(folder / "trials.tsv", rows)
                path = folder / "roi_psc.npy"
            else:
                diag = pd.read_csv(audit / f"{key}_diagnostics.tsv", sep="\t")
                check(
                    method == "OLS"
                    and np.array_equal(rows.trial, diag.trial)
                    and np.allclose(rows.onset, diag.onset, rtol=0, atol=1e-5),
                    "Trial mismatch",
                )
                path = audit / f"{key}_lsa_betas.npy"
            x = np.load(path)
            check(x.shape == (len(rows), len(mask)) and np.isfinite(x).all(), "Bad trial array")
            patterns[task, run] = x[:, mask].astype(float)
            events[task, run] = rows
    values, runs = measure(patterns, events)
    return values.assign(subject=sub, method=method), runs.assign(subject=sub)


def summarize(frame, screen):
    check(
        not frame.duplicated(["subject", "method", "model", "metric"]).any(),
        "Duplicate participant diagnostics",
    )
    rows = []
    for method, table in frame.groupby("method"):
        for sample, keep in [
            ("available", screen.subject),
            ("lower_motion", screen.loc[screen.lower_motion, "subject"]),
        ]:
            selected = table[table.subject.isin(keep)]
            for (model, metric), data in selected.groupby(["model", "metric"]):
                n = len(data)
                diff = data.difference.mean()
                width = t.ppf(0.975, n - 1) * data.difference.sem() if n > 1 else np.nan
                rows.append(
                    dict(
                        method=method,
                        sample=sample,
                        n=n,
                        model=model,
                        metric=metric,
                        programmed=data.programmed.mean(),
                        shift_pp=data.shift_pp.mean(),
                        difference=diff,
                        low=diff - width,
                        high=diff + width,
                    )
                )
    return pd.DataFrame(rows)


def follow(batch, out, watch):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Wrong cohort")
    screen = screening(batch, subjects)
    out.mkdir(mode=0o700, exist_ok=True)
    stop = batch / "feat-lsa/logs/cohort.exit"
    deadline = time.monotonic() + 96 * 3600
    scores = {}
    runs = []
    with (out / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = stop.exists() or time.monotonic() >= deadline
            before = len(scores)
            for method in ("OLS", "FILM"):
                for sub in subjects:
                    if (method, sub) in scores:
                        continue
                    if method == "FILM" and not all(ready(batch, sub, k) for k in (ACT, ICT)):
                        continue
                    frame, design = subject(batch, sub, method)
                    scores[method, sub] = frame
                    if method == "OLS":
                        runs.append(design)
            if len(scores) != before:
                frame = pd.concat(scores.values(), ignore_index=True)
                save_table(out / "runs.tsv", pd.concat(runs, ignore_index=True))
                save_table(out / "participants.tsv", frame)
                save_table(out / "summary.tsv", summarize(frame, screen))
                print(time.ctime(), len(runs), "OLS", len(scores) - len(runs), "FILM", flush=True)
            if not watch:
                return
            if ended or len(scores) == 2 * len(subjects):
                missing = [s for s in subjects if ("FILM", s) not in scores]
                check(not missing, f"Incomplete FILM diagnostics: {missing}")
                return
            time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--watch", action="store_true")
    follow(**vars(parser.parse_args()))
