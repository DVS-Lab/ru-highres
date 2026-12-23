"""Paired regional contrasts and matched archive comparisons, with group-only output."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from continuous import targets
from feat_queue import save_table
from feedback import TASKS, check
from guess_queue import validate
from guessing_transfer import MEASURES
from manuscript_stats import holm, interval, tsv
from regional import film_trials
from searchlight import label_set

REGIONS = ("ventral", "dorsal", "anterior", "posterior")
C = "programmed_minus_shift"


def contrasts(wide):
    """Region-specific exclusions affect only pairs that include that region."""
    a = wide.reindex(columns=REGIONS)
    pairs = dict(
        ventral_minus_dorsal=a.ventral - a.dorsal,
        anterior_minus_posterior=a.anterior - a.posterior,
        ventral_minus_anterior=a.ventral - a.anterior,
        ventral_minus_posterior=a.ventral - a.posterior,
        dorsal_minus_anterior=a.dorsal - a.anterior,
        dorsal_minus_posterior=a.dorsal - a.posterior,
        striatum_minus_hippocampus=(a.ventral + a.dorsal - a.anterior - a.posterior)
        / 2,
    )
    return {
        **{k: a[k].dropna() for k in REGIONS},
        **{k: v.dropna() for k, v in pairs.items()},
    }


def group_rows(values, **keys):
    return [dict(**keys, roi=k, **interval(v)) for k, v in contrasts(values).items()]


def amean(batch, root, subject):
    """Association of mean trial PSC with each target after within-run controls."""
    with np.load(batch / "first-level/results" / subject / "grid.npz") as grid:
        masks = {name: grid[name] for name in ("ventral", "dorsal")}
        count = len(grid["indices"])
    result = {name: {} for name in masks}
    for task in TASKS:
        events = targets(batch, subject, task)
        names = ["points"] if task == "affective" else ["shift_pp", "programmed"]
        for rows, data in film_trials(root / subject, task, events, count):
            y, p, _ = label_set(rows, task, names)
            for name, mask in masks.items():
                pred = p @ data[:, mask].mean(1)
                norm = np.linalg.norm(pred, axis=1)
                check((norm > 0).all(), "Flat striatal time series")
                for k, r in zip(names, (pred * y.T).sum(1) / norm, strict=True):
                    result[name].setdefault(k, []).append(r)
    for name, metrics in result.items():
        check(all(len(v) == 2 for v in metrics.values()), "Unpaired runs")
        entry = {k: np.mean(v) for k, v in metrics.items()}
        yield dict(
            subject=subject,
            roi=name,
            **entry,
            points_minus_shift=entry["points"] - entry["shift_pp"],
            points_minus_programmed=entry["points"] - entry["programmed"],
        )


def trends(frame):
    """Eight opportunities for an 'any region or task' claim, per binning scheme."""
    rows = []
    for (model, roi), data in frame[
        frame.roi.isin(REGIONS) & (frame.coverage >= 0.5)
    ].groupby(["model", "roi"]):
        check(data.subject.is_unique, "Duplicate trend scores")
        for task in TASKS:
            rows.append(
                dict(
                    model=model,
                    roi=roi,
                    task=task,
                    **interval(data["diagonal_trend_" + task]),
                )
            )
    result = pd.DataFrame(rows)
    check(result.groupby("model").size().eq(8).all(), "Incomplete trend family")
    result["holm_eight"] = result.groupby("model").p.transform(holm)
    return result


def main_task(review, original, out, subjects=None):
    ext = review / "extension21"
    paired = ext / "paired"
    all_rsa = tsv(paired / "rsa_participants.tsv")
    scores = tsv(paired / "transfer_participants.tsv").query("train=='both'")
    limits = (0, 0.5, 0.8)
    if subjects is not None:
        all_rsa = all_rsa[all_rsa.subject.isin(subjects)]
        scores = scores[scores.subject.isin(subjects)]
        check(
            set(scores.subject) == set(all_rsa.subject) == set(subjects),
            "Roster mismatch",
        )
        limits = (0,)
    save_table(out / "trends.tsv", trends(all_rsa))
    rsa = all_rsa.query("model=='programmed'").copy()
    n = 21 if subjects is None else len(subjects)
    keys = ["subject", "roi"]
    coverage = rsa[keys + ["coverage"]]
    check(coverage.coverage.between(0, 1, inclusive="right").all(), "Invalid coverage")
    scores = scores.merge(coverage, on=keys, validate="many_to_one", how="left")
    results = []
    for model, g in scores.groupby("model"):
        check(
            g.subject.nunique() == n and len(g) == 4 * n and g.coverage.notna().all(),
            "Incomplete cohort",
        )
        for limit in limits:
            eligible = g[g.coverage >= limit]
            for k in ("programmed", "shift_pp", C):
                values = eligible.pivot(index="subject", columns="roi", values=k)
                results.extend(group_rows(values, model=model, metric=k, limit=limit))
    rsa["pooled_average"] = (rsa.pooled_affective + rsa.pooled_informative) / 2
    for limit in limits:
        for k in (
            "independent_difference",
            "independent_average",
            "pooled_difference",
            "pooled_average",
        ):
            w = rsa[rsa.coverage >= limit].pivot(
                index="subject", columns="roi", values=k
            )
            results.extend(group_rows(w, model="rsa", metric=k, limit=limit))
            for key in REGIONS:
                result = interval((w[key] - w.V1V2).dropna())
                results.append(
                    dict(
                        model="rsa",
                        metric=k,
                        limit=limit,
                        roi=key + "_minus_visual",
                        **result,
                    )
                )
    save_table(out / "regions.tsv", pd.DataFrame(results))
    response = []
    for batch, expanded in [(original, review / "film24"), (ext, ext / "film24")]:
        for sub in json.loads((batch / "participants.json").read_text()):
            if subjects is not None and sub not in subjects:
                continue
            for model, root in [
                ("standard", batch / "feat-lsa"),
                ("motion24", expanded),
            ]:
                response.extend(
                    dict(row, model=model) for row in amean(batch, root, sub)
                )
    rows = []
    for model, g in pd.DataFrame(response).groupby("model"):
        check(
            len(g) == 2 * n and set(g.subject) == set(scores.subject),
            "Striatal cohort mismatch",
        )
        for metric in MEASURES[1:]:
            w = g.pivot(index="subject", columns="roi", values=metric)
            w["ventral_minus_dorsal"] = w.ventral - w.dorsal
            for k in w:
                summary = dict(model=model, metric=metric, roi=k, **interval(w[k]))
                if subjects is not None:
                    leave_one_out = (w[k].sum() - w[k]) / (len(w) - 1)
                    summary.update(
                        loo_min=leave_one_out.min(), loo_max=leave_one_out.max()
                    )
                rows.append(summary)
    save_table(out / "activation.tsv", pd.DataFrame(rows))


def compare(new, old, limit, metrics=MEASURES):
    records = []
    for (mode, roi), g in new.groupby(["mode", "roi"]):
        live = g[g.coverage >= limit].set_index("subject", verify_integrity=True)
        prev = old[(old["mode"] == mode) & (old.roi == roi)].set_index(
            "subject", verify_integrity=True
        )
        common = live.index.intersection(prev.index)
        for k in metrics:
            for label, values in [
                ("film", live[k]),
                ("archive_matched", prev.loc[common, k]),
                ("film_matched", live.loc[common, k]),
                ("change", live.loc[common, k] - prev.loc[common, k]),
            ]:
                if len(values) < 2:
                    continue
                reference = 0.5 if k == "held_out_auc" and label != "change" else 0
                records.append(
                    dict(
                        model=label,
                        mode=mode,
                        roi=roi,
                        limit=limit,
                        metric=k,
                        **interval(values, reference),
                    )
                )
    return records


def guess(batch, archive, out, exit_file):
    subjects = json.loads((batch / "participants.json").read_text())
    old = tsv(archive / "private.tsv")
    validate(old, sorted(set(old.subject)))
    check(
        len(subjects) == len(set(subjects)) == 19
        and len(set(old.subject) & set(subjects)) == 15,
        "Unexpected cohort overlap",
    )
    root = batch / "film24"
    deadline = time.monotonic() + 96 * 3600
    last = 0
    while True:
        ended = exit_file.exists()
        if (root / "interim.tsv").exists():
            frame = tsv(root / "interim.tsv")
            actual = sorted(set(frame.subject))
            check(set(actual) <= set(subjects), "Unexpected participant")
            validate(frame, actual)
            if len(actual) > last:
                last = len(actual)
                print(
                    time.ctime(),
                    "complete pairs",
                    last,
                    "matched",
                    len(set(actual) & set(old.subject)),
                    flush=True,
                )
                if last >= 2:
                    records = [
                        row for limit in (0, 0.5) for row in compare(frame, old, limit)
                    ]
                    save_table(
                        out / "descriptive.tsv",
                        pd.DataFrame(records).drop(columns=["p", "t"]),
                    )
        if ended:
            check(
                exit_file.read_text().strip() == "0" and last == len(subjects),
                "Incomplete scoring",
            )
            save_table(out / "comparison.tsv", pd.DataFrame(records))
            break
        check(time.monotonic() < deadline, "Timeout waiting for FILM")
        time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("review", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--original", type=Path)
    opt.add_argument("--guess", type=Path, nargs=2, metavar=("BATCH", "SCORE_EXIT"))
    a = cli.parse_args()
    a.out.mkdir(mode=0o700)
    if a.original:
        main_task(a.review, a.original, a.out)
    else:
        guess(a.guess[0], a.review / "extension21/guess-v3", a.out, a.guess[1])
