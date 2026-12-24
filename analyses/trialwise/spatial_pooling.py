"""Exploratory within-ROI spatial pooling of the main-task unsmoothed FILM maps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cross_task import decode, labels
from feat_queue import save_table
from feature_inputs import participants
from feedback import TASKS, check
from guess_film import checked_runs
from information_levels import add_frequency
from manuscript_stats import interval, tsv
from regional import LEVELS, contrasts
from reliability import correlation
from review_rsa import support

ROIS = ("ventral", "dorsal", "anterior", "posterior")
WIDTHS = (2, 3)
OFFSETS = tuple(product((0, 0.5), repeat=3))


def pooling(xyz, width, offset):
    """Each occupied cube gets its in-mask mean, repeated on the original support."""
    cells = np.floor(xyz / width + offset).astype(int)
    _, group, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    group = group.ravel()

    def project(x):
        values = np.zeros((len(count), len(x)))
        np.add.at(values, group, x.T)
        return (values / count[:, None])[group].T

    return project


def metrics(blocks, levels, targets):
    # Correlate across independent runs, never within a shared run.
    maps = {}
    for key, x in blocks.items():
        maps[key] = np.stack([x[levels[key] == k].mean(0) for k in LEVELS])
    a, b = [np.stack([maps[task, r] for r in (1, 2)]) for task in TASKS]
    rsa = contrasts(a, b)
    means = [m.mean(1) for m in (a, b)]
    centered = {k: (x - x.mean(axis=1, keepdims=True))[None] for k, x in blocks.items()}
    scores = decode(centered, targets, np.array([a.shape[-1]]))
    prob, shift = scores[0, ..., 0].mean(axis=(0, 1))
    return dict(
        feedback_repeat=correlation(*np.mean(means, axis=0)),
        task_difference_repeat=correlation(*(means[0] - means[1])),
        independent_average=rsa["independent_average"],
        independent_difference=rsa["independent_difference"],
        programmed=prob,
        shift_pp=shift,
        programmed_minus_shift=prob - shift,
    )


def scales(blocks, xyz, levels, targets):
    yield "unpooled", metrics(blocks, levels, targets)
    for width in WIDTHS:
        averages, details = [], []
        for offset in OFFSETS:
            project = pooling(xyz, width, offset)
            coarse = {k: project(x) for k, x in blocks.items()}
            detail = {k: x - coarse[k] for k, x in blocks.items()}
            averages.append(metrics(coarse, levels, targets))
            details.append(metrics(detail, levels, targets))
        for name, values in [("pooled", averages), ("detail", details)]:
            frame = pd.DataFrame(values)
            check(np.isfinite(frame.values).all(), "Invalid offset score")
            yield f"{name}_{width}", frame.mean().to_dict()


def participant(job):
    batch, model, cache, sub = job
    ref, masks, _ = support(batch, sub, batch / "jobs" / sub)
    runs, valid = checked_runs(None, None, sub, batch, model, ref, TASKS)
    spacing = np.asarray(ref.header.get_zooms()[:3])
    np.testing.assert_allclose(spacing, [1.758, 1.758, 1.8], atol=0.001)
    folder = cache / sub
    with np.load(folder / "grid.npz") as grid:
        for roi in ROIS[:2]:
            np.testing.assert_array_equal(grid[roi], masks[roi][valid])
    arrays, levels, targets = {}, {}, {}
    for key, (_, rows, _) in runs.items():
        task, run = key
        f = folder / f"{task}_{run}"
        events = tsv(f.with_suffix(".tsv"))
        np.testing.assert_array_equal(
            events[["scan", "trial"]], rows[["scan", "trial"]]
        )
        x = np.load(f.with_suffix(".npy"), mmap_mode="r")
        check(x.shape == (len(rows), valid.sum()), "Wrong trial grid")
        arrays[key] = x
        targets[key] = labels(rows, task)
        levels[key] = (
            np.rint(10 * add_frequency(rows).programmed)
            if task == "informative"
            else rows.legacy_level
        ).to_numpy()
        check(set(levels[key]) == set(LEVELS), "Missing level")
    result = []
    for roi in ROIS:
        mask = masks[roi]
        check(not (mask & ~valid).any(), "Missing FILM support")
        blocks = {k: x[:, mask[valid]] for k, x in arrays.items()}
        xyz = np.argwhere(mask) * spacing
        for scale, values in scales(blocks, xyz, levels, targets):
            result.append(dict(subject=sub, roi=roi, scale=scale, **values))
    return result


def summarize(frame):
    base = frame.set_index(["scale", "subject", "roi"])
    check(base.index.is_unique and np.isfinite(base.values).all(), "Invalid scores")
    results = []
    for metric in base:
        wide = base[metric].unstack("roi")
        wide["ventral_minus_dorsal"] = wide.ventral - wide.dorsal
        wide["ventral_minus_anterior"] = wide.ventral - wide.anterior
        wide["striatum_minus_hippocampus"] = (
            wide.ventral + wide.dorsal - wide.anterior - wide.posterior
        ) / 2
        for roi, column in wide.items():
            scores = column.unstack("scale")
            for width in WIDTHS:
                scores[f"unpooled_minus_{width}"] = (
                    scores.unpooled - scores[f"pooled_{width}"]
                )
            for scale, values in scores.items():
                results.append(
                    dict(metric=metric, roi=roi, scale=scale, **interval(values))
                )
    return pd.DataFrame(results)


def verify(summary, roster):
    observed = summary.query("scale == 'unpooled'").set_index(["metric", "roi"])
    rsa = tsv(roster / "expanded_rsa.tsv")
    rsa = rsa.loc[
        (rsa.model == "programmed")
        & (rsa["mode"] == "independent")
        & rsa.metric.isin(["average", "difference"])
        & rsa.roi.isin(ROIS)
    ].copy()
    rsa["metric"] = "independent_" + rsa.metric
    mvpa = tsv(roster / "regions.tsv")
    mvpa = mvpa.loc[(mvpa.model == "motion24") & mvpa.roi.isin(ROIS)]
    expected = pd.concat([rsa, mvpa]).set_index(["metric", "roi"])
    check(
        len(expected) == 20 and expected.index.is_unique and expected.n.eq(19).all(),
        "Wrong reference",
    )
    cols = ["mean", "low", "high"]
    np.testing.assert_allclose(
        observed.loc[expected.index, cols], expected[cols], atol=2e-6, rtol=0
    )


def run(original, review, cache, roster, out, workers):
    ext = review / "extension21"
    subjects = participants(roster)
    check(
        len(subjects) == 19 and subjects == set(p.name for p in cache.glob("sub-*")),
        "Wrong cohort",
    )
    jobs = [
        (batch, model, cache, s)
        for batch, model in [(original, review / "film24"), (ext, ext / "film24")]
        for s in sorted(subjects & participants(batch))
    ]
    check(len(jobs) == len({j[-1] for j in jobs}) == 19, "Batch mismatch")
    out.mkdir(mode=0o700)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, result in enumerate(pool.map(participant, jobs), 1):
            rows.extend(result)
            print("Scored", n, "of", len(jobs), flush=True)
    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    verify(summary, roster)
    save_table(out / "participants.tsv", frame)
    save_table(out / "summary.tsv", summary)
    print("Verified unpooled estimates against RSA and transfer references")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "review", "cache", "roster", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
