"""Within-person consistency of adjusted feedback slopes in independent runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from continuous import targets
from estimates import grid_rois
from feat_queue import save_table
from feedback import TASKS, check
from guess_film import patterns, score
from guess_queue import validate
from guessing_transfer import MEASURES, worker
from manuscript_stats import interval, tsv
from regional import film_trials
from reliability import correlation
from pilot import SOURCES, voxels
from review_rsa import support
from reward_review import compare
from searchlight import label_set
from visual_control import trial_rows


def slopes(runs, names, task, masks):
    pairs = []
    for i, (rows, data) in enumerate(runs, 1):
        check(rows.run.eq(i).all(), "Incorrect run order")
        y, _, _ = label_set(rows, task, names)
        pairs.append(y.T @ data)
    check(len(pairs) == 2, "Expected a pair of runs")
    for roi, m in masks.items():
        for j, name in enumerate(names):
            value = correlation(pairs[0][j, m], pairs[1][j, m])
            check(np.isfinite(value), "Invalid slope correlation")
            yield dict(roi=roi, metric=name, value=value)


def complete_runs(folder, task, events, count, missing):
    for i, (rows, data) in enumerate(film_trials(folder, task, events, count), 1):
        if missing is not None:
            ref, mask = missing
            feat = folder / f"{task}_{i}.feat"
            for name in ("mask", "stats/sigmasquareds"):
                check(
                    (voxels(feat / (name + ".nii.gz"), ref)[mask] > 0).all(),
                    "Missing support",
                )
            pe = trial_rows(feat / "trials.tsv", rows).pe
            data = np.column_stack([data, patterns(feat, np.where(mask), ref, pe)])
        yield rows, data


def subject_maps(job):
    batch, expanded, sub, revision = job
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        masks = {roi: grid[roi] for roi in grid_rois(grid)}
        count = len(grid["indices"])
    missing = None
    if revision and "anterior" not in masks:
        # Early releases cached only regions above the original coverage cutoff.
        ref, full, coverage = support(batch, sub, batch / "jobs" / sub)
        check(coverage["anterior"] >= 0.5, "Check anterior coverage")
        missing = ref, full["anterior"]
        n = int(missing[1].sum())
        masks = {roi: np.pad(mask, (0, n)) for roi, mask in masks.items()}
        masks["anterior"] = np.arange(count + n) >= count
    if revision:
        check(set(masks) == set(SOURCES), "Missing region on revision roster")
    results = []
    for task in TASKS:
        events = targets(batch, sub, task)
        names = ["points"] if task == "affective" else ["shift_pp", "programmed"]
        for model, root in [("standard", batch / "feat-lsa"), ("motion24", expanded)]:
            runs = complete_runs(root / sub, task, events, count, missing)
            for entry in slopes(runs, names, task, masks):
                results.append(dict(subject=sub, model=model, **entry))
    return results


def main_maps(original, review, out, roster=None, workers=1):
    ext = review / "extension21"
    ids = None if roster is None else set(json.loads(roster.read_text()))
    jobs = [
        (batch, expanded, sub, ids is not None)
        for batch, expanded in [(original, review / "film24"), (ext, ext / "film24")]
        for sub in json.loads((batch / "participants.json").read_text())
        if ids is None or sub in ids
    ]
    if ids is not None:
        check(
            len(ids) in (19, 20) and {j[2] for j in jobs} == ids,
            "Check revision roster",
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = [entry for group in pool.map(subject_maps, jobs) for entry in group]
    records = []
    for (roi, metric), g in pd.DataFrame(results).groupby(["roi", "metric"]):
        w = g.pivot(index="subject", columns="model", values="value")
        if ids is None:
            check(len(w) == 21 or roi == "anterior", "Unexpected sample")
        else:
            check(
                set(w.index) == ids and w.notna().all().all(),
                "Incomplete revision sample",
            )
        w["change"] = w.motion24 - w.standard
        for model, values in w.items():
            records.append(
                dict(roi=roi, metric=metric, model=model, **interval(values))
            )
    save_table(out / "main.tsv", pd.DataFrame(records))


def verify(rows, ref, sub):
    frame = pd.DataFrame(rows)
    validate(frame, [sub])
    a, b = [
        x.query("mode=='pattern'").sort_values("roi")
        for x in (frame, ref[ref.subject == sub])
    ]
    np.testing.assert_array_equal(a.roi, b.roi)
    np.testing.assert_allclose(a[MEASURES], b[MEASURES], atol=1e-6)
    return a


def follow(batch, original, review, archive, out, stop):
    ext = review / "extension21"
    old = tsv(ext / "guess-v3/private.tsv")
    subjects = set(json.loads((batch / "participants.json").read_text()))
    sources = {
        s: src
        for src in (original, ext)
        for s in json.loads((src / "participants.json").read_text())
    }
    overlap = subjects.intersection(old.subject)
    check(
        len(subjects) == 19 and len(overlap) == 15 and subjects <= sources.keys(),
        "Unexpected cohort",
    )
    historical, current = {}, {}
    root = batch / "film24"
    deadline = time.monotonic() + 96 * 3600
    while True:
        finished = stop.exists()
        pending = [
            s for s in sorted(subjects - current.keys()) if (root / f"{s}.tsv").exists()
        ]
        for s in pending:
            current[s] = verify(score(batch, root, s), tsv(root / f"{s}.tsv"), s)
            if s in overlap:
                historical[s] = verify(worker((sources[s], s), archive), old, s)
            print(
                time.ctime(),
                "scored",
                len(current),
                "matched",
                len(historical),
                flush=True,
            )
        if finished:
            check(
                stop.read_text().strip() == "0"
                and len(current) == 19
                and len(historical) == 15,
                "Incomplete queue",
            )
        if (pending or finished) and len(historical) >= 2:
            records = compare(
                pd.concat(current.values()),
                pd.concat(historical.values()),
                0.5,
                ["gain_map_r"],
            )
            data = pd.DataFrame(records)
            save_table(out / "descriptive.tsv", data.drop(columns=["p", "t"]))
            if finished:
                save_table(out / "matched.tsv", data)
                return
        check(time.monotonic() < deadline, "Timeout waiting for scores")
        time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ["original", "review", "out"]:
        cli.add_argument(k, type=Path)
    cli.add_argument(
        "--guess", type=Path, nargs=3, metavar=("PADDED", "ARCHIVE", "SCORE_EXIT")
    )
    cli.add_argument("--roster", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    if a.roster and a.guess:
        cli.error("Use revision_cohort.py for guessing on a revision roster")
    a.out.mkdir(mode=0o700)
    main_maps(a.original, a.review, a.out, a.roster, a.workers)
    if a.guess:
        batch, archive, stop = a.guess
        follow(batch, a.original, a.review, archive, a.out, stop)
