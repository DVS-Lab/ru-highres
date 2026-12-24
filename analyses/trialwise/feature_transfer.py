"""Matched, exploratory feature comparisons on the unsmoothed 24-term FILM maps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso

from cross_task import auc, partial_r
from feat_queue import save_table
from feedback import TASKS, check
from guessing_transfer import training_target
from manuscript_stats import interval, tsv
from searchlight import label_set, predict

BASE = "two_means"
METHODS = [BASE, "parcels", "pca10", "reliable", "lasso_pcr"]
METRICS = {
    "main": ["programmed", "shift_pp", "programmed_minus_shift"],
    "guess": [
        "held_out_auc",
        "points",
        "programmed",
        "shift_pp",
        "points_minus_shift",
        "points_minus_programmed",
    ],
}


def standardize(train, test):
    center = train.mean(0)
    sd = train.std(0)
    sd[sd < 1e-10] = 1
    return (train - center) / sd, (test - center) / sd


def components(train, test):
    # Dual PCA avoids a voxel-by-voxel covariance matrix. Fit only on source trials.
    a, b = standardize(train, test)
    d, u = np.linalg.eigh(a @ a.T)
    ix = np.flatnonzero(d > d[-1] * 1e-10)[::-1]
    check(len(ix) >= 10, "Insufficient PCA rank")
    s = np.sqrt(d[ix])
    return u[:, ix] * s, (b @ (a.T @ u[:, ix])) / s


def sparse(train, test, y):
    """LASSO on standardized PC scores with a fixed fraction of each alpha_max."""
    a, b = standardize(train, test)
    predictions, counts = [], []
    for target in y.T:
        peak = np.max(np.abs(a.T @ target)) / len(a)
        check(peak > 1e-12, "No usable components")
        model = Lasso(alpha=0.5 * peak, max_iter=10000, tol=1e-8).fit(a, target)
        check(model.n_iter_ < 10000 and np.any(model.coef_), "Failed sparse fit")
        predictions.append(model.predict(b))
        counts.append(np.count_nonzero(model.coef_))
    return np.column_stack(predictions), counts


def stable(train, y):
    """Rank voxels by the weaker signed-consistent correlation in two temporal halves."""
    parts = []
    for idx in np.array_split(np.arange(len(y)), 2):
        x = train[idx] - train[idx].mean(0)
        v = y[idx] - y[idx].mean()
        scale = np.linalg.norm(v) * np.linalg.norm(x, axis=0)
        parts.append(
            np.divide(v @ x, scale, out=np.zeros(x.shape[1]), where=scale > 1e-10)
        )
    a, b = parts
    strength = np.sign(a * b) * np.minimum(np.abs(a), np.abs(b))
    n = max(1, int(np.ceil(train.shape[1] * 0.01)))
    keep = np.argsort(-strength, kind="stable")[:n]
    check(strength[keep].min() > 0, "Too few consistent voxels")
    return keep


def ridge(train, test, y):
    return predict(train[None], test[None], y, np.array([train.shape[1]]))[0]


def features(train, test, y):
    a, b = components(train, test)
    yield "pca10", ridge(a[:, :10], b[:, :10], y), [10] * y.shape[1]
    yield "lasso_pcr", *sparse(a, b, y)
    ids = [stable(train, col) for col in y.T]
    pred = np.column_stack(
        [
            ridge(train[:, i], test[:, i], col[:, None])
            for col, i in zip(y.T, ids, strict=True)
        ]
    )
    yield "reliable", pred, [len(i) for i in ids]


def parcel_means(x, labels):
    # Preserve the label number as the column index for cross-person models.
    result = np.full((len(x), 118), np.nan)
    for number in np.flatnonzero(np.bincount(labels) >= 30):
        if number:
            result[:, number] = x[:, labels == number].mean(axis=1)
    return result


def load_case(cache, sub, analysis):
    folder = cache / sub
    guess = analysis == "guess"
    with np.load(folder / "grid.npz") as grid:
        support = grid["both"] if guess else np.ones_like(grid["both"])
        labels = grid["labels"][support]
        regions = [grid[roi][support] for roi in ("ventral", "dorsal")]
    arrays, small, labs = {}, {}, {}
    for task in [*TASKS, *(["card"] if guess else [])]:
        for i in (1, 2):
            key = task, i
            f = folder / f"{task}_{i}"
            rows = tsv(f.with_suffix(".tsv"))
            check(
                rows.run.eq(i).all() and rows.trial.is_monotonic_increasing,
                "Unexpected trial order",
            )
            x = np.load(f.with_suffix(".npy"), mmap_mode="r")
            if task == "card":
                labs[key] = (training_target(rows)[0], rows.outcome.to_numpy() == 3)
            else:
                x = x[:, support]
                names = (
                    ["points"] if task == "affective" else ["programmed", "shift_pp"]
                )
                labs[key] = label_set(rows, task, names)[:2]
            check(x.shape == (len(rows), len(labels)), "Grid mismatch")
            arrays[key] = x
            small[key] = {
                BASE: np.column_stack([x[:, mask].mean(1) for mask in regions]),
                "parcels": parcel_means(x, labels),
            }
    return arrays, small, labs


def destinations(keys, source, guess):
    return [key for key in keys if key[0] != source[0] or (guess and key != source)]


def measure(pred, dest, labs, guess):
    blocks = np.split(pred, np.cumsum([len(labs[k][0]) for k in dest])[:-1])
    values = []
    for k, z in zip(dest, blocks, strict=True):
        y, p = labs[k]
        if k[0] == "card":
            values.append(dict(held_out_auc=auc(z[None], p[:, None])[0, 0]))
        else:
            r = partial_r(z[None], y, p)[0]
            if guess and k[0] == "affective":
                values.append(dict(points=r.item()))
            else:
                values.append(dict(programmed=r[0], shift_pp=r[1]))
    return pd.DataFrame(values).mean().to_dict()


def participant_scores(folds, guess):
    rows = pd.DataFrame(folds)
    cols = ["programmed", "shift_pp"] + (["points", "held_out_auc"] if guess else [])
    check(np.isfinite(rows[cols]).all().all(), "Incomplete folds")
    check(not rows.duplicated(["source", "method"]).any(), "Duplicate fold")
    check(rows.groupby("method").size().eq(2 if guess else 4).all(), "Wrong fold count")
    result = rows.groupby("method")[cols].mean()
    if guess:
        result["points_minus_shift"] = result.points - result.shift_pp
        result["points_minus_programmed"] = result.points - result.programmed
    else:
        result["programmed_minus_shift"] = result.programmed - result.shift_pp
    return result.reset_index()


def worker(job):
    cache, sub, analysis = job
    guess = analysis == "guess"
    arrays, small, labs = load_case(cache, sub, analysis)
    folds = []
    for source in arrays:
        if guess and source[0] != "card":
            continue
        dest = destinations(arrays, source, guess)
        y = labs[source][0]

        def record(method, pred, counts):
            folds.append(
                dict(
                    source="_".join(map(str, source)),
                    method=method,
                    features_min=min(counts),
                    features_max=max(counts),
                    **measure(pred, dest, labs, guess),
                )
            )

        for name in (BASE, "parcels"):
            x = small[source][name]
            keep = np.isfinite(x).all(0)
            test = np.concatenate([small[k][name][:, keep] for k in dest])
            record(name, ridge(x[:, keep], test, y), [keep.sum()])
        test = np.concatenate([arrays[k] for k in dest])
        for name, pred, counts in features(arrays[source], test, y):
            record(name, pred, counts)
        del test
    return (
        analysis,
        sub,
        participant_scores(folds, guess),
        pd.DataFrame(folds),
        small,
        labs,
    )


def pooled_features(people, held, source, dest, name):
    """The held participant contributes neither labels nor features to fitting."""
    training = [people[s] for s in sorted(people) if s != held]
    blocks = [small[source][name] for small, _ in training]
    present = np.stack([np.isfinite(x).all(0) for x in blocks])
    kept = present.mean(0) >= 0.8
    x = np.concatenate(blocks)[:, kept]
    y = np.concatenate([labs[source][0] for _, labs in training])
    test = np.concatenate([people[held][0][k][name] for k in dest])[:, kept]
    means = np.nanmean(x, axis=0)
    return np.where(np.isnan(x), means, x), np.where(np.isnan(test), means, test), y


def held_person(job):
    people, sub, analysis = job
    guess = analysis == "guess"
    small, labs = people[sub]
    folds = []
    for source in small:
        if guess and source[0] != "card":
            continue
        dest = destinations(small, source, guess)
        for method, name in [(BASE, BASE), ("parcel_lasso_pcr", "parcels")]:
            train, test, y = pooled_features(people, sub, source, dest, name)
            if name == BASE:
                pred = ridge(train, test, y)
            else:
                a, b = standardize(train, test)
                pca = PCA(svd_solver="full").fit(a)
                keep = pca.explained_variance_ > pca.explained_variance_[0] * 1e-10
                pred, _ = sparse(
                    pca.transform(a)[:, keep], pca.transform(b)[:, keep], y
                )
            folds.append(
                dict(source=source, method=method, **measure(pred, dest, labs, guess))
            )
    return participant_scores(folds, guess).assign(analysis=analysis, subject=sub)


def cross_person_summary(frame, expected):
    # Training sets overlap across people. Do not attach ordinary independent t tests.
    rows = []
    for analysis, people in expected.items():
        data = frame[frame.analysis == analysis]
        for metric in METRICS[analysis]:
            w = data.pivot(index="subject", columns="method", values=metric)
            check(
                set(w.index) == people
                and set(w.columns) == {BASE, "parcel_lasso_pcr"}
                and np.isfinite(w).all().all(),
                "Missing held-person scores",
            )
            change = w.parcel_lasso_pcr - w[BASE]
            rows.append(
                dict(
                    analysis=analysis,
                    metric=metric,
                    n=len(w),
                    baseline=w[BASE].mean(),
                    parcel_lasso_pcr=w.parcel_lasso_pcr.mean(),
                    difference=change.mean(),
                    improved=int((change > 0).sum()),
                )
            )
    return pd.DataFrame(rows)


def summary(frame, expected):
    results = []
    for analysis, people in expected.items():
        data = frame[frame.analysis == analysis]
        for metric in METRICS[analysis]:
            w = data.pivot(index="subject", columns="method", values=metric)
            check(
                set(w.index) == people
                and set(w.columns) == set(METHODS)
                and np.isfinite(w).all().all(),
                "Unpaired feature scores",
            )
            for method in METHODS:
                row = dict(analysis=analysis, method=method, metric=metric)
                results.append(
                    dict(
                        row,
                        estimate="score",
                        **interval(w[method], 0.5 if metric == "held_out_auc" else 0),
                    )
                )
                if method != BASE:
                    results.append(
                        dict(
                            row,
                            estimate="paired_change",
                            **interval(w[method] - w[BASE]),
                        )
                    )
    return pd.DataFrame(results)


def run(cache, out, workers):
    inventory = json.loads((cache / "inventory.json").read_text())
    expected = {
        key: {x["subject"] for x in inventory if x[field]}
        for key, field in [("main", "main"), ("guess", "paired")]
    }
    check(
        len(inventory) == len(expected["main"]) == 19 and len(expected["guess"]) == 17,
        "Unexpected cohort",
    )
    out.mkdir(mode=0o700)
    jobs = [
        (cache, s, analysis)
        for s in sorted(expected["main"])
        for analysis in expected
        if s in expected[analysis]
    ]
    scores, folds = [], []
    pooled = {key: {} for key in expected}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for analysis, sub, table, detail, small, labs in pool.map(worker, jobs):
            scores.append(table.assign(analysis=analysis, subject=sub))
            folds.append(detail.assign(analysis=analysis, subject=sub))
            pooled[analysis][sub] = small, labs
            print("Completed", len(scores), "of", len(jobs), flush=True)
        held = [(pooled[k], s, k) for _, s, k in jobs]
        cross = pd.concat(pool.map(held_person, held), ignore_index=True)
    save_table(out / "held_people.tsv", cross)
    save_table(out / "held_summary.tsv", cross_person_summary(cross, expected))
    frame = pd.concat(scores, ignore_index=True)
    save_table(out / "participants.tsv", frame)
    save_table(out / "folds.tsv", pd.concat(folds, ignore_index=True))
    save_table(out / "summary.tsv", summary(frame, expected))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    run(**vars(cli.parse_args()))
