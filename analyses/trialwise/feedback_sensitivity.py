"""Matched-trial RSA and cross-game transfer of prior probability vs. belief change."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from continuous import targets
from cross_task import ACT, ICT, DIRECTIONS, FOLDS, partial_r
from estimates import eligibility, grid_rois
from feat_queue import save_table
from feedback import check
from information_levels import add_frequency
from manuscript_stats import interval, holm
from regional import LEVELS, film_trials
from searchlight import label_set, local_patterns, predict
from transfer_qc import screening

LETTER_TARGETS = ("programmed", "p_prior", "shift_pp")


def draws(levels, count, repeats, rng):
    """Uniform subsets without replacement within each run and level."""
    groups = []
    for label in LEVELS:
        ids = np.flatnonzero(levels == label)
        check(len(ids) >= count > 0, "Missing or undersized cell")
        idx = np.argsort(rng.random((repeats, len(ids))), axis=1)[:, :count]
        groups.append(ids[idx])
    return np.stack(groups, axis=1)


def unit(x):
    centered = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    check((norm > 1e-12).all(), "Undefined correlation")
    return centered / norm


def trend(first, second):
    """One correlation with levels per resample, not one per trial or voxel."""

    diagonal = (unit(first) * unit(second)).sum(axis=-1)
    return unit(diagonal) @ unit(LEVELS)


def trial_slope(runs, labels):
    """Linear slope of mean same-level trial-pair r, weighting all four levels equally."""
    # Dot products of level means of unit patterns average all cross-run trial
    # correlations exactly. Do not renormalize the level means.
    means = []
    for patterns, codes in zip(runs, labels, strict=True):
        check(
            len(patterns) == len(codes) and np.array_equal(np.unique(codes), LEVELS),
            "Expected four nonempty levels",
        )
        normalized = unit(patterns)
        means.append(np.stack([normalized[codes == v].mean(axis=0) for v in LEVELS]))
    first, second = means
    similarity = (first * second).sum(axis=1)
    x = LEVELS - LEVELS.mean()
    return (similarity @ x) / (x @ x)


def balance(arrays, masks, levels, repeats, rng):
    """Use the same n for both tasks and all levels within each run ordinal."""
    counts = {k: np.array([(a == v).sum() for v in LEVELS]) for k, a in levels.items()}
    check(
        all(c.sum() == len(levels[k]) and (c > 0).all() for k, c in counts.items()),
        "Invalid or missing level",
    )
    minima = {i: min(counts[t, i].min() for t in (ACT, ICT)) for i in (1, 2)}
    ids = {k: draws(v, minima[k[1]], repeats, rng) for k, v in levels.items()}
    results = []
    for roi, keep in masks.items():
        stats = {}
        for task in (ACT, ICT):
            runs = [arrays[task, i][:, keep].astype(float) for i in (1, 2)]
            full = [
                np.stack([a[levels[task, i] == v].mean(axis=0) for v in LEVELS])
                for i, a in enumerate(runs, 1)
            ]
            stats["full_" + task] = float(trend(*full))
            stats["slope_" + task] = trial_slope(runs, [levels[task, i] for i in (1, 2)])
            estimates = []
            for start in range(0, repeats, 64):
                batch = [
                    a[ids[task, i][start : start + 64]].mean(axis=2) for i, a in enumerate(runs, 1)
                ]
                estimates.append(trend(*batch))
            values = np.concatenate(estimates)
            stats["balanced_" + task] = values.mean()
            stats["mcse_" + task] = values.std(ddof=1) / np.sqrt(repeats)
        for kind in ("full", "balanced", "slope"):
            stats[kind + "_difference"] = stats[kind + "_" + ACT] - stats[kind + "_" + ICT]
        stats["contrast_change"] = stats["balanced_difference"] - stats["full_difference"]
        stats["letter_change"] = stats["balanced_informative"] - stats["full_informative"]
        results.append(dict(roi=roi, minimum_first=minima[1], minimum_second=minima[2], **stats))
    return results


def adjusted_targets(rows, task, within=False):
    if task == ACT:
        return label_set(rows, task, ("points",))
    raw = add_frequency(rows)
    unit, project, retained = label_set(rows, task, LETTER_TARGETS)
    np.testing.assert_allclose(project, np.broadcast_to(project[0], project.shape), atol=1e-10)
    if not within:
        return unit, project, retained
    # Remove all static deck-by-letter differences in the residual space. The programmed
    # probability is constant within a cell and is deliberately not scored in this model.
    cell = pd.get_dummies([f"{int(t.deck)}:{t.outcome}" for t in rows.itertuples()]).to_numpy(float)
    residual = project[0] @ cell
    basis, singular, _ = np.linalg.svd(residual, full_matrices=False)
    extra = basis[:, singular > 1e-8]
    p = project[0] - extra @ extra.T
    np.testing.assert_allclose(p @ cell, 0, atol=1e-8)
    np.testing.assert_allclose(p @ raw.programmed, 0, atol=1e-8)
    check(np.trace(p) >= 5 - 1e-6, "Low residual degrees of freedom")
    names = LETTER_TARGETS[1:]
    y = raw[list(names)].to_numpy(float)
    centered = y - y.mean(axis=0)
    adjusted = p @ y
    fraction = (adjusted**2).sum(axis=0) / (centered**2).sum(axis=0)
    check((fraction > 1e-6).all(), "Insufficient within-cell variation")
    return (
        adjusted / np.linalg.norm(adjusted, axis=0),
        np.stack([p, p]),
        dict(zip(names, fraction, strict=True)),
    )


def transfer(arrays, masks, events, within):
    labels = {key: adjusted_targets(table, key[0], within) for key, table in events.items()}
    names = LETTER_TARGETS[1:] if within else LETTER_TARGETS
    model = "within_cell" if within else "standard"
    diagnostics = []
    for i in (1, 2):
        y, project, fraction = labels[ICT, i]
        diagnostics.append(
            dict(
                model=model,
                run=i,
                df=np.trace(project[0]),
                **fraction,
                prior_shift_r=y[:, -2] @ y[:, -1],
            )
        )
    records = []
    for roi, mask in masks.items():
        ids = np.flatnonzero(mask)[None]
        blocks = {k: local_patterns(arrays[k].T, ids) for k in events}
        n = np.array([ids.shape[1]])
        directions = []
        for source, target in DIRECTIONS:
            folds = []
            for i, j in FOLDS:
                y = labels[source, i][0]
                test, p, _ = labels[target, j]
                pred = predict(blocks[source, i], blocks[target, j], y, n)
                folds.append(partial_r(pred, test, p)[0])
            directions.append(np.mean(folds, axis=0))
        for train, values in zip(
            (ACT, ICT, "both"), [*directions, np.mean(directions, axis=0)], strict=True
        ):
            record = dict(zip(names, values, strict=True))
            record["prior_minus_shift"] = record["p_prior"] - record["shift_pp"]
            if not within:
                record["programmed_minus_shift"] = record["programmed"] - record["shift_pp"]
                record["programmed_minus_prior"] = record["programmed"] - record["p_prior"]
            records.append(dict(roi=roi, model=model, train=train, **record))
    return records, diagnostics


def film_inputs(batch, sub):
    check(eligibility(batch / "jobs" / sub) == "ready", "Not QC released")
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        masks = {roi: grid[roi] for roi in grid_rois(grid)}
        nvox = len(grid["indices"])
    arrays, events, levels = {}, {}, {}
    for task in (ACT, ICT):
        hits = targets(batch, sub, task)
        for i, (rows, values) in enumerate(
            film_trials(batch / "feat-lsa" / sub, task, hits, nvox), 1
        ):
            events[task, i] = rows
            arrays[task, i] = values
            levels[task, i] = (
                rows.points.to_numpy()
                if task == ACT
                else np.rint(10 * add_frequency(rows).programmed).astype(int).to_numpy()
            )
    check(sorted(r.scan.iloc[0] for r in events.values()) == [1, 2, 3, 4], "Check run order")
    return arrays, masks, events, levels


def participant(batch, sub, repeats, rng):
    arrays, masks, events, levels = film_inputs(batch, sub)
    rsa = balance(arrays, masks, levels, repeats, rng)
    standard, base = transfer(arrays, masks, events, False)
    within, extra = transfer(arrays, masks, events, True)
    return tuple(
        pd.DataFrame(data).assign(subject=sub) for data in (rsa, standard + within, base + extra)
    )


def validate(batch, matched, rsa, scores):
    reference = pd.read_csv(matched, sep="\t")
    prior = reference[reference.model == "programmed"].set_index(["subject", "roi"]).sort_index()
    current = rsa.set_index(["subject", "roi"], verify_integrity=True).sort_index()
    check(current.index.equals(prior.index), "Check RSA cohort")
    for task in (ACT, ICT):
        np.testing.assert_allclose(
            current["full_" + task], prior["diagonal_trend_" + task], atol=1e-5, rtol=0
        )
    original = pd.read_csv(batch / "cross-task/roi_subjects.tsv", sep="\t")
    keys = ["subject", "roi", "train_task"]
    expected = original.pivot(index=keys, columns="information", values="r").sort_index()
    directional = scores[(scores.model == "standard") & (scores.train != "both")]
    now = (
        directional.rename(columns={"train": "train_task"})
        .set_index(keys, verify_integrity=True)
        .sort_index()
    )
    check(now.index.equals(expected.index), "Check transfer cohort")
    np.testing.assert_allclose(now[expected.columns], expected, atol=1e-6, rtol=0)


def summaries(data, fields, screen):
    results = []
    for (model, train, roi), rows in data.groupby(["model", "train", "roi"]):
        for name in fields[model]:
            participants = rows.set_index("subject", verify_integrity=True)[name]
            for sample, include in [
                ("all", screen.subject),
                ("lower_motion", screen.loc[screen.lower_motion, "subject"]),
            ]:
                values = participants[participants.index.isin(include)]
                check(len(values) > 2 and np.isfinite(values).all(), "Missing participant estimate")
                loo = (values.sum() - values) / (len(values) - 1)
                results.append(
                    dict(
                        model=model,
                        train=train,
                        roi=roi,
                        metric=name,
                        sample=sample,
                        loo_min=loo.min(),
                        loo_max=loo.max(),
                        **interval(values),
                    )
                )
    frame = pd.DataFrame(results)
    groups = frame.groupby(["model", "train", "metric", "sample"])
    check(groups.size().eq(4).all(), "Expected four anatomical tests")
    frame["holm_four"] = groups.p.transform(holm)
    return frame


def run(batch, matched, out, repeats=2000, seed=271828):
    subjects = sorted(json.loads((batch / "participants.json").read_text()))
    check(len(subjects) == len(set(subjects)) == 19 and repeats >= 2, "Check cohort or draws")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    results = [
        participant(batch, sub, repeats, np.random.default_rng(seq))
        for sub, seq in zip(
            subjects, np.random.SeedSequence(seed).spawn(len(subjects)), strict=True
        )
    ]
    rsa, scores, diag = [pd.concat(rows, ignore_index=True) for rows in zip(*results, strict=True)]
    validate(batch, matched, rsa, scores)
    screen = screening(batch, subjects)
    rsa_cols = [k for k in rsa if k.startswith(("full_", "balanced_", "slope_"))] + [
        "letter_change",
        "contrast_change",
    ]
    fields = {
        "standard": [
            *LETTER_TARGETS,
            "programmed_minus_shift",
            "prior_minus_shift",
            "programmed_minus_prior",
        ],
        "within_cell": [*LETTER_TARGETS[1:], "prior_minus_shift"],
    }
    rsas = summaries(rsa.assign(model="rsa", train="both"), {"rsa": rsa_cols}, screen)
    transfer_summary = summaries(scores, fields, screen)
    design_summary = (
        diag.groupby("model")[["df", *LETTER_TARGETS, "prior_shift_r"]].mean().reset_index()
    )
    for name, data in [
        ("balance", rsa.assign(repeats=repeats, seed=seed)),
        ("transfer", scores),
        ("design", diag),
        ("design_summary", design_summary),
        ("balance_summary", rsas),
        ("transfer_summary", transfer_summary),
    ]:
        save_table(out / f"{name}.tsv", data)
    print(
        "Trials per cell:",
        rsa[["minimum_first", "minimum_second"]].min().min(),
        "to",
        rsa[["minimum_first", "minimum_second"]].max().max(),
        "max MC SE",
        rsa.filter(regex="^mcse_").max().max(),
    )
    print(design_summary.round(4))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("matched", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=271828)
    run(**vars(parser.parse_args()))
