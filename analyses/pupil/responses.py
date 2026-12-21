"""Participant-weighted pupil gradients and prospective choice checks."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import sem, t

from evidence import bonus_accuracy, score_letters
from paired import check, history, pair
from synchronize import cleaned, epochs, window
from choices import score
from feedback import trials

TASKS = {"affective": "points", "informative": "shift_pp"}


def collect(bids, aligned, cache):
    audit = pd.read_csv(aligned / "audit.tsv", sep="\t")
    check(audit.key.is_unique, "Duplicate runs")
    blocks = []
    for row in audit[audit.screen.eq(True)].itertuples():
        person, tag, _ = row.key.split("_")
        task = {"aff": "affective", "inf": "informative"}[tag]
        data = pair(history(bids / person, task), aligned, row.key)
        check(data.usable.sum() == row.usable, "Inconsistent audit")
        data["gaze_r"] = row.gaze_r
        with np.load(cache / (row.key + ".npz"), allow_pickle=False) as z:
            area, x = cleaned(z, row.hz, row.units)
            time = z["time"]
            fb = data.onset.to_numpy()
            for k, shift in [("early", -0.1), ("late", 0.1)]:
                ep = epochs(time, area, fb + shift, row.hz)
                data[k] = 100 * ep.delta / ep.baseline
                data[k + "_base"] = ep.baseline
            for name, v in [
                ("gx", x),
                ("gy", np.where(np.isfinite(area), z["samples"][1], np.nan)),
            ]:
                pos, coverage = window(time, v, fb, 0.5, 2.5, row.hz)
                data[name] = np.where(coverage >= 0.7, pos, np.nan)
        blocks.append(data)
    return pd.concat(blocks, ignore_index=True)


def estimate(g, target, mode="primary"):
    y = g.pupil
    base = g.baseline
    if mode in ("early", "late"):
        y = g[mode]
        base = g[mode + "_base"]
    if mode == "additive":
        y = 100 * (g.post - base) / base.median()
    x = g[target]
    if mode != "raw_units":
        x = (x - x.mean()) / x.std()
    cols = [np.ones(len(g))]
    if mode != "unadjusted":
        cols.extend([base / base.median(), g.trial / 40, g.latency])
        if g.task.iloc[0] == "informative":
            cols.extend(pd.get_dummies(g.outcome, drop_first=True).to_numpy().T)
        if mode == "gaze":
            cols.extend([g.gx, g.gy])
        if mode == "history":
            cols.extend([(g.trial / 40) ** 2, g.exposure])
            cols.extend(pd.get_dummies(g.deck, drop_first=True).to_numpy().T)
    z = np.column_stack(cols)
    design = np.column_stack((z, x))
    check(np.isfinite(design).all() and np.isfinite(y).all(), "Missing observations")
    b, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    check(rank > np.linalg.matrix_rank(z) and len(g) > rank + 2, "Unidentified effect")
    return b[-1]


def gradients(rows, target, mode="primary"):
    data = rows[rows.usable].copy()
    if mode == "positive_gaze":
        data = data[data.gaze_r > 0]
    if mode == "gaze":
        data = data.dropna(subset=["gx", "gy"])
    if mode in ("early", "late", "shared"):
        data = data.dropna(subset=["early", "late"])
    runs = {}
    for key, g in data.groupby(["person", "run"]):
        runs[key] = estimate(g, target, mode)
    return pd.Series(runs).groupby(level=0).mean()


def describe(values):
    x = np.asarray(values, float)
    check(len(x) >= 2 and np.isfinite(x).all(), "Insufficient participants")
    mean = x.mean()
    half = t.ppf(0.975, len(x) - 1) * sem(x)
    loo = (x.sum() - x) / (len(x) - 1)
    return dict(
        n=len(x),
        mean=mean,
        ci=[mean - half, mean + half],
        positive=int(sum(x > 0)),
        loo=[loo.min(), loo.max()],
    )


def benefit(project, people):
    folders = sorted(
        p for p in (project / "EVfiles").glob("sub-*") if (p / "quartile_subj_run1.tsv").exists()
    )
    check(
        len(folders) == 21 and people.issubset({p.name for p in folders}), "Check behavioral cohort"
    )
    blocks = []
    for folder in folders:
        rows = trials(folder, "informative", archive=True).dropna(subset=["outcome"]).copy()
        rows["shift_pp"] = score_letters(rows)
        blocks.append(rows.assign(person=folder.name))
    full = pd.concat(blocks, ignore_index=True)
    results = {}
    for key, cohort in [
        ("behavior", full),
        ("eye_participants_both_runs", full[full.person.isin(people)]),
    ]:
        results[key] = score(cohort, "informative", extra=("shift_pp",))
        results[key]["model_bonus_fraction"] = {
            str(r): describe([bonus_accuracy(g[g.run <= r]) for _, g in cohort.groupby("person")])
            for r in (1, 2)
        }
    return results


def analyze(rows, project):
    stats = {}
    effects = {}
    for task, target in TASKS.items():
        all_rows = rows[rows.task == task]
        valid = all_rows[all_rows.usable]
        effects[task] = gradients(all_rows, target)
        outputs = dict(
            trials=len(valid),
            answered=len(all_rows),
            runs=valid.groupby(["person", "run"]).ngroups,
            average_response=describe(
                valid.groupby(["person", "run"]).pupil.mean().groupby(level=0).mean()
            ),
            models={
                k: describe(gradients(all_rows, target, k))
                for k in [
                    "primary",
                    "unadjusted",
                    "raw_units",
                    "additive",
                    "history",
                    "positive_gaze",
                    "gaze",
                    "early",
                    "shared",
                    "late",
                ]
            },
        )
        if task == "affective":
            levels = valid.groupby(["person", "run", "points"]).pupil.mean().unstack()
            per_person = levels.groupby(level=0).mean()
            outputs["point_means"] = {
                str(int(k)): describe(v.dropna()) for k, v in per_person.items()
            }
            outputs["four_minus_one"] = describe(
                (levels[4] - levels[1]).groupby(level=0).mean().dropna()
            )
            outputs["retention"] = all_rows.groupby("points").usable.mean().to_dict()
        else:
            outputs["other_models"] = {
                k: describe(gradients(all_rows, k))
                for k in ["shift_prior2", "surprise_bits", "update_bits"]
            }
            outputs["shift_range"] = valid.shift_pp.quantile([0, 0.25, 0.5, 0.75, 1]).tolist()
            outputs["correlations"] = (
                valid[["shift_pp", "trial", "exposure", "surprise_bits", "update_bits"]]
                .corr()
                .shift_pp.to_dict()
            )
            outputs["choice"] = benefit(project, set(valid.person))
            outputs["retention"] = (
                all_rows.groupby(pd.qcut(all_rows.shift_pp, 4, labels=False))
                .usable.mean()
                .to_dict()
            )
        stats[task] = outputs
    matched = pd.DataFrame(effects).dropna()
    stats["paired"] = {k: describe(v) for k, v in matched.items()}
    stats["paired"]["difference"] = describe(matched.affective - matched.informative)
    return stats, pd.DataFrame(effects)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("bids", "aligned", "cache", "project", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700)
    rows = collect(args.bids, args.aligned, args.cache)
    result, effects = analyze(rows, args.project)
    effects.to_csv(args.out / "effects.tsv", sep="\t", na_rep="n/a")
    (args.out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
