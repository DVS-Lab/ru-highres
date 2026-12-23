"""Pilot affective-reward transfer using matched historical trial Z maps only.

High/low guesses yield gains or losses without teaching a contingency
relevant to future choices. Neutral feedback and lapses are not losses.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr

from continuous import targets
from cross_task import auc
from feat_queue import save_table
from feedback import check, TASKS
from manuscript_stats import interval, holm, tsv
from pilot import SOURCES
from reliability import correlation
from searchlight import label_set, local_patterns, predict

MEASURES = [
    "held_out_auc",
    "points",
    "shift_pp",
    "programmed",
    "points_minus_shift",
    "points_minus_programmed",
]
TARGETS = ("points", "shift_pp", "programmed")


def guessing_trials(rows, archived):
    check(len(rows) == len(archived) == 45, "Incomplete guessing run")
    hit = rows.lapse.eq(0)
    high = rows.loc[hit, "ishigh"]
    card = rows.loc[hit, "cardvalue"]
    outcome = rows.loc[hit, "outcome"]
    check(
        rows.lapse.isin([0, 1]).all()
        and high.isin([0, 1]).all()
        and card.isin(range(1, 10)).all()
        and np.all(np.diff(rows.decisionphase_onset) > 0)
        and np.isfinite(rows.loc[hit, ["RT", "feedback_onset"]].to_numpy()).all(),
        "Invalid guessing log",
    )
    expected = np.where(card == 5, 2, np.where((card > 5) == high.astype(bool), 3, 1))
    check(np.array_equal(expected, outcome), "Incorrect gain/loss coding")
    codes = rows.outcome.map({1: "loss", 2: "neutral", 3: "gain"}).where(hit, "lapse")
    check(np.array_equal(codes, archived.label), "Guessing labels out of order")
    np.testing.assert_allclose(
        archived.onset,
        np.where(hit, rows.feedback_onset, rows.decisionphase_onset),
        atol=1e-4,
        rtol=0,
    )
    selected = hit & rows.outcome.isin([1, 3])
    x = rows.loc[selected].copy()
    x["trial"] = np.flatnonzero(selected) + 1
    check(
        x.outcome.value_counts().reindex([1, 3], fill_value=0).min() >= 5,
        "Few observations",
    )
    return x


def training_target(rows):
    t = rows.trial.to_numpy() / 45
    # Adjust for response side, latency and position, not the revealed card.
    cov = np.column_stack([np.ones(len(t)), rows.ishigh, rows.RT, t, t**2])
    y = rows.outcome.to_numpy(float) - 2
    project = np.eye(len(rows)) - cov @ np.linalg.pinv(cov)
    z = project @ y
    check(np.linalg.norm(z) > 1.0e-6, "No residual valence variation")
    return (z / np.linalg.norm(z))[:, None], project


def evaluate(train, games, tests, pattern):
    n = train[0].shape[1]

    def block(x):
        return (
            local_patterns(x.T, np.arange(n)[None])
            if pattern
            else x.mean(1)[None, :, None]
        )

    blocks = [block(d) for d in train]
    scores = []
    for i, source in enumerate(blocks):
        y, project = training_target(games[i])
        row = {}
        if not pattern:
            adjusted = project @ source[0, :, 0]
            check(np.linalg.norm(adjusted) > 1e-9, "Constant mean response")
            row["gain_response"] = (adjusted @ y[:, 0]) / np.linalg.norm(adjusted)

        def apply(test):
            if pattern:
                return predict(source, test, y, np.array([n]))[0, :, 0]
            # A single ROI mean with sign learned solely in the training run.
            return test[0, :, 0] * np.sign(row["gain_response"])

        pred = apply(blocks[1 - i])
        pos = games[1 - i].outcome.to_numpy() == 3
        held = auc(pred[None, :, None], pos[:, None])[0, 0]
        row["held_out_auc"] = held
        for task, names in [
            ("affective", ["points"]),
            ("informative", ["shift_pp", "programmed"]),
        ]:
            values = []
            for run in (1, 2):
                images, ev = tests[task, run]
                target, project, _ = label_set(ev, task, names)
                fitted = project @ apply(block(images))
                lengths = np.linalg.norm(fitted, axis=1)
                check(np.all(lengths > 1e-9), "Constant prediction")
                values.append(np.sum(fitted * target.T, axis=1) / lengths)
            row.update(zip(names, np.mean(values, axis=0), strict=True))
        row.update(
            points_minus_shift=row["points"] - row["shift_pp"],
            points_minus_programmed=row["points"] - row["programmed"],
        )
        scores.append(row)
    result = pd.DataFrame(scores).mean().to_dict()
    if pattern:
        # Spatial consistency of adjusted gain slopes, not classifier accuracy.
        slopes = [
            training_target(rows)[0].T @ values
            for rows, values in zip(games, train, strict=True)
        ]
        result["gain_map_r"] = correlation(*slopes)
        check(np.isfinite(result["gain_map_r"]), "Flat guessing contrast")
    if not pattern:
        # Opposite signs cancel exactly in the mean-only transfer estimates.
        result["opposed_signs"] = int(
            scores[0]["gain_response"] * scores[1]["gain_response"] < 0
        )
        # Recover each task's unflipped mean-activation slope for between-person tests.
        for name in TARGETS:
            result["response_" + name] = scores[0][name] * np.sign(
                scores[0]["gain_response"]
            )
    return result


def associations(group, draws=10000):
    """Paired bootstrap of differences in correlations with the same gain response."""
    x = group.gain_response.to_numpy()
    y = group[["response_" + k for k in TARGETS]].to_numpy()
    check(len(x) >= 6 and group.subject.is_unique, "Incomplete participant pairs")
    check(np.isfinite(x).all() and np.isfinite(y).all(), "Missing response")

    def correlations(a, b):
        u = a - a.mean(axis=1, keepdims=True)
        v = b - b.mean(axis=1, keepdims=True)
        denominator = np.linalg.norm(u, axis=1)[:, None] * np.linalg.norm(v, axis=1)
        with np.errstate(invalid="ignore"):
            return (u[:, :, None] * v).sum(axis=1) / denominator

    # Identical participant resampling for all endpoints; no trial-level inference.
    idx = np.random.default_rng(427).integers(len(x), size=(draws, len(x)))
    sample = correlations(x[idx], y[idx])
    sample = sample[np.isfinite(sample).all(1)]
    check(len(sample) >= 0.99 * draws, "Unstable bootstrap")
    r = np.array([pearsonr(x, col)[0] for col in y.T])
    check(np.isfinite(r).all(), "Constant response")
    loo = np.array([np.delete(np.arange(len(x)), i) for i in range(len(x))])
    jack = correlations(x[loo], y[loo])
    check(np.isfinite(jack).all(), "Unstable leave-one-out estimate")

    def contrasts(a):
        return np.concatenate([a, a[..., :1] - a[..., 1:]], axis=-1)

    low, high = np.quantile(contrasts(sample), [0.025, 0.975], axis=0)
    return pd.DataFrame(
        dict(
            metric=[*TARGETS, "points_minus_shift", "points_minus_programmed"],
            n=len(x),
            estimate=contrasts(r),
            low=low,
            high=high,
            loo_min=contrasts(jack).min(0),
            loo_max=contrasts(jack).max(0),
        )
    )


def archived_data(root, batch, sub):
    label = sub.removeprefix("sub-")
    folder = root / "MVPA/data" / sub
    g = tsv(folder / "Delgado_card_behavior.csv")
    c = tsv(folder / f"{sub}_labels.csv")
    check(
        len(g) == 90 and len(c) == 160 and (g["sub"].astype(str) == label).all(),
        "Wrong log",
    )
    np.testing.assert_array_equal(c.run, np.repeat(np.arange(1, 5), 40))
    np.testing.assert_array_equal(c["0"], np.tile(np.arange(1, 41), 4))
    indices = {}
    games = []
    for i in (1, 2):
        raw = loadmat(
            root / "Behavior" / label / f"{label}_GuessingGame{i}.mat",
            simplify_cells=True,
        )
        games.append(
            guessing_trials(pd.DataFrame(raw["data"]), g.iloc[45 * (i - 1) : 45 * i])
        )
    for task in TASKS:
        hits = targets(batch, sub, task)
        for i in (1, 2):
            ev = hits[hits.run == i]
            scan = ev.scan.unique().item()
            x = c[(c.run == scan) & (c["3"] == 0)]
            check(
                x.type.eq(task[0]).all() and np.array_equal(x["0"], ev.trial),
                "Wrong game order",
            )
            if task == "affective":
                np.testing.assert_array_equal(x["2"], ev.points)
            indices[task, i] = (x.index.to_numpy(), ev)
    # Concatenation order is defined by the archive's sorted run and trial filenames.
    files = (folder / f"{sub}_mrfiles.csv").read_text().splitlines()
    check(
        len(files) == 160
        and all(
            p.endswith(
                f"/{label}/Stats1_run{k // 40 + 1}_2mm_trialbytrial.feat/stats/ztrial{k % 40 + 1:02d}.nii.gz"
            )
            for k, p in enumerate(files)
        ),
        "Check concatenated card order",
    )
    guess = nib.load(folder / "DelgadoCard_func.nii.gz")
    card = nib.load(folder / f"{sub}_func.nii.gz")
    check(
        guess.shape == (*card.shape[:3], 90)
        and card.shape[-1] == 160
        and np.allclose(guess.affine, card.affine),
        "Different archive grids",
    )
    target = (card.shape[:3], card.affine)
    masks = {
        roi: resample_from_to(
            nib.load(batch / "refs" / f"{stem}.nii.gz"), target, order=0
        ).get_fdata()
        > 0
        for roi, stem in SOURCES.items()
    }
    union = np.logical_or.reduce(list(masks.values()))

    def maps(image, game, runs, count):
        data = image.get_fdata(dtype=np.float32, caching="unchanged")[union].T
        for i in range(runs):
            paths = sorted(
                (root / game / label).glob(f"*run{i + 1}_*.feat/stats/ztrial*.nii.gz")
            )
            check(len(paths) == count, "Missing source trial maps")
            for j in (0, count - 1):
                src = nib.load(paths[j])
                np.testing.assert_allclose(src.affine, image.affine, atol=1.0e-5)
                np.testing.assert_allclose(
                    src.get_fdata()[union], data[i * count + j], atol=1.0e-5
                )
        return data

    a = maps(guess, "guessinggame", 2, 45)
    b = maps(card, "cardtask", 4, 40)
    chunks = [a[:45], a[45:], *np.split(b, 4)]
    valid = np.logical_and.reduce(
        [np.isfinite(x).all(0) & (x.std(0) > 0) for x in chunks]
    )
    return games, indices, a, b, {k: m[union] & valid for k, m in masks.items()}, masks


def worker(job, root):
    batch, sub = job
    games, indices, a, b, masks, full = archived_data(root, batch, sub)
    rows = []
    for roi, mask in masks.items():
        check(mask.sum() > 10, "Empty common ROI")
        train = [
            a[45 * i + g.trial.to_numpy() - 1][:, mask].astype(float)
            for i, g in enumerate(games)
        ]
        tests = {
            key: (b[idx][:, mask].astype(float), ev)
            for key, (idx, ev) in indices.items()
        }
        for mode in ("pattern", "mean"):
            rows.append(
                dict(
                    subject=sub,
                    roi=roi,
                    mode=mode,
                    voxels=mask.sum(),
                    coverage=mask.sum() / full[roi].sum(),
                    **evaluate(train, games, tests, mode == "pattern"),
                )
            )
    print(sub, "checked", flush=True)
    return rows


def run(root, original, extension, out, workers):
    jobs = []
    for batch in (original, extension):
        for sub in json.loads((batch / "participants.json").read_text()):
            d = root / "MVPA/data" / sub
            if all(
                (d / f).is_file()
                for f in [
                    "DelgadoCard_func.nii.gz",
                    "Delgado_card_behavior.csv",
                    f"{sub}_func.nii.gz",
                    f"{sub}_labels.csv",
                ]
            ):
                jobs.append((batch, sub))
    check(
        len(jobs) == len({s for _, s in jobs}) and len(jobs) > 2,
        "Unexpected archive overlap",
    )
    out.mkdir(mode=0o700)
    with ProcessPoolExecutor(workers) as pool:
        results = pool.map(partial(worker, root=root), jobs)
        data = pd.DataFrame([row for group in results for row in group])
    summarize(out, data)


def summarize(out, data):
    save_table(out / "private.tsv", data)
    summary = []
    between = []
    for (mode, roi), g in data.groupby(["mode", "roi"]):
        extra = []
        if mode == "mean":
            extra = ["gain_response", *["response_" + k for k in TARGETS]]
            between.append(associations(g).assign(roi=roi))
        for name in MEASURES + extra:
            summary.append(
                dict(
                    mode=mode,
                    roi=roi,
                    metric=name,
                    opposed_signs=int(g.opposed_signs.sum())
                    if mode == "mean"
                    else None,
                    minimum_coverage=g.coverage.min(),
                    **interval(g[name], 0.5 if name == "held_out_auc" else 0.0),
                )
            )
    table = pd.DataFrame(summary)
    table["holm_four"] = table.groupby(["mode", "metric"]).p.transform(holm)
    save_table(out / "group.tsv", table)
    save_table(out / "associations.tsv", pd.concat(between, ignore_index=True))
    print(table.query("roi=='ventral'").round(5).to_string(index=False))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "original", "extension", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
