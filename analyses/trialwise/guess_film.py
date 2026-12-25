"""Whole-slab motion24 FILM and independent affective-reward transfer."""

import argparse
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import loadmat

from continuous import targets
from feat_lsa import design, fit_stats, image
from feat_queue import save_table
from feedback import TASKS, check
from film_motion import checked
from guessing_transfer import evaluate, guessing_trials
from manuscript_stats import tsv
from pilot import nuisance, responses, SOURCES
from review_nuisance import motion24
from review_rsa import support
from visual_control import trial_rows


def events(raw, bids, run):
    decision = bids[bids.trial_type.isin(["choice", "missed_trial"])]
    fb = (
        bids[bids.trial_type != "choice"].rename(columns={"trial_type": "label"}).copy()
    )
    fb["label"] = fb.label.replace({"missed_trial": "lapse"})
    selected = guessing_trials(raw, fb)
    check(
        len(decision) == 45
        and bids.onset.is_monotonic_increasing
        and (bids.duration > 0).all()
        and bids.onset.min() >= 0
        and (bids.onset + bids.duration).max() <= 544,
        "Wrong guessing timing",
    )
    hit = raw.lapse.eq(0)
    np.testing.assert_array_equal(decision.trial_type.eq("choice"), hit)
    np.testing.assert_allclose(
        decision.onset, raw.decisionphase_onset, rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(fb.loc[hit.to_numpy(), "duration"], 0.75)
    np.testing.assert_allclose(decision.loc[~hit.to_numpy(), "duration"], 2.0)
    # The card stays highlighted for another half second after the response.
    for key in ("duration", "response_time"):
        np.testing.assert_allclose(
            decision.loc[hit.to_numpy(), key],
            raw.loc[hit, "RT"] + 0.5,
            rtol=0,
            atol=1e-4,
        )
    rows = raw[["outcome", "ishigh", "RT"]].copy()
    rows["scan"] = rows["run"] = run
    rows["trial"] = np.arange(1, 46)
    rows["choice_onset"] = decision.onset.to_numpy()
    rows["choice_duration"] = decision.duration.to_numpy()
    rows["onset"] = fb.onset.to_numpy()
    rows["duration"] = fb.duration.to_numpy()
    rows.loc[~hit, ["outcome", "onset", "duration"]] = np.nan
    rows["decode"] = rows.trial.isin(selected.trial)
    return rows


def labels(batch, behavior):
    folder = batch / "labels"
    folder.mkdir(mode=0o700)
    for sub in json.loads((batch / "participants.json").read_text()):
        num = sub.removeprefix("sub-")
        for i in (1, 2):
            f = behavior / num / f"{num}_GuessingGame{i}.mat"
            raw = pd.DataFrame(loadmat(f, simplify_cells=True)["data"])
            path = (
                batch
                / "jobs"
                / sub
                / "pilot/input"
                / sub
                / "func"
                / f"{sub}_task-card_run-{i:02}_events.tsv"
            )
            save_table(folder / f"{sub}_{i}.tsv", events(raw, tsv(path), i))
    print("All guessing labels and timings checked", flush=True)


def frame_for(rows, times, conf, names):
    hits = rows[rows.outcome.notna()]
    misses = rows[rows.outcome.isna()]
    columns = [f"outcome_{i}" for i in hits.trial]
    frame = pd.DataFrame(responses(times, hits.onset, hits.duration), columns=columns)
    for k, group in [("decisions", hits), ("misses", misses)]:
        if len(group):
            frame[k] = responses(times, group.choice_onset, group.choice_duration).sum(
                1
            )
    frame["intercept"] = 1.0
    return motion24(pd.concat([frame, pd.DataFrame(conf, columns=names)], axis=1)), hits


def main_rois(batch, sub):
    source = json.loads((batch / "sources.json").read_text())[sub]
    original = Path(source["batch"])
    ref, masks, coverage = support(original, sub, original / "jobs" / sub)
    return (
        original,
        Path(source["model"]),
        ref,
        {k: masks[k] for k in SOURCES},
        coverage,
    )


def fit(batch, root, sub, run, *, single=False):
    start = time.monotonic()
    job = batch / "jobs" / sub
    check(
        json.loads((job / "status.json").read_text())["step"] == "complete"
        and set(json.loads((job / "checks.json").read_text())["runs"])
        == {f"task-card_run-{i:02}" for i in ((run,) if single else (1, 2))},
        "Preprocessing not released",
    )
    func = job / "derivatives" / sub / "func"
    stem = f"{sub}_task-card_run-{run:02}"
    base = stem + "_space-T1w_desc-"
    meta = json.loads((func / (base + "preproc_bold.json")).read_text())
    check(
        meta["SliceTimingCorrected"]
        and meta["RepetitionTime"] == 2
        and 0 <= meta["StartTime"] < 2,
        "Missing STC",
    )
    times = meta["StartTime"] + 2 * np.arange(272)
    conf, fd, names = nuisance(
        func / (stem + "_desc-confounds_timeseries.tsv"), volumes=272
    )
    rows = tsv(batch / "labels" / f"{sub}_{run}.tsv")
    frame, hits = frame_for(rows, times, conf, names)
    hits = hits.assign(
        fd=[fd[(times >= t) & (times < t + 8)].mean() for t in hits.onset]
    )
    check(
        np.isfinite(hits.fd).all() and len(hits) + rows.outcome.isna().sum() == 45,
        "Invalid labels",
    )
    out = root / sub / f"card_{run}.feat"
    out.mkdir(parents=True, mode=0o700)
    (out / "logs").mkdir()
    x = design(frame, hits, out, volumes=272)
    _, _, ref, masks, _ = main_rois(batch, sub)
    obj = nib.load(func / (base + "preproc_bold.nii.gz"))
    check(
        obj.shape == (*ref.shape, 272)
        and np.allclose(obj.affine, ref.affine, atol=1e-4)
        and np.isclose(obj.header.get_zooms()[3], 2),
        "Wrong run space or timing",
    )
    mask = image(func / (base + "brain_mask.nii.gz"), ref) > 0
    y = obj.get_fdata(dtype=np.float32, caching="unchanged")
    y[~mask] = 0
    check(np.isfinite(y).all(), "Nonfinite BOLD")
    mean = y.mean(axis=3, dtype=np.float64)
    excluded = mask & (mean <= 0)
    check(excluded.sum() < mask.sum() * 0.01, "Review signal loss")
    mask &= ~excluded
    mean[excluded] = 0
    y[excluded] = 0
    union = np.logical_or.reduce(list(masks.values())) & mask
    idx = np.where(union)
    check(10 < union.sum() < mask.sum() / 5, "Not a whole-slab mask")
    for name, v in [
        ("mask", mask.astype("u1")),
        ("nonpositive", excluded.astype("u1")),
        ("mean_func", mean.astype("f4")),
    ]:
        nib.save(nib.Nifti1Image(v, ref.affine), out / (name + ".nii.gz"))
    nib.save(
        nib.Nifti1Image(y, obj.affine, obj.header), out / "filtered_func_data.nii.gz"
    )
    del y
    fit_stats(
        out,
        sub,
        "card",
        run,
        hits,
        x,
        ref,
        idx,
        mask,
        mean,
        excluded,
        start,
        realignment_terms=24,
        volumes=272,
        frames_over_half_mm=int((fd > 0.5).sum()),
    )


def patterns(folder, indices, ref, pe):
    mean = image(folder / "mean_func.nii.gz", ref)[indices]
    check((mean > 0).all(), "Invalid mean")
    return np.stack(
        [
            100.0
            * image(folder / "stats" / f"pe{i}.nii.gz", ref)[indices].astype(float)
            / mean
            for i in pe
        ]
    )


def checked_runs(batch, root, sub, original, model, ref, tasks):
    """Check trial correspondence and physical support before extracting any features."""
    common = np.ones(ref.shape, dtype=bool)
    runs = {}
    versions = set()
    for task in tasks:
        target = None if task == "card" else targets(original, sub, task)
        for i in (1, 2):
            folder = (root if task == "card" else model) / sub / f"{task}_{i}.feat"
            mark = checked(folder, (sub, task, i))
            versions.add(mark["fsl"])
            check(mark["realignment_terms"] == 24, "Wrong motion model")
            if task == "card":
                expected = tsv(batch / "labels" / f"{sub}_{i}.tsv").dropna(
                    subset=["outcome"]
                )
                observed = tsv(folder / "trials.tsv")
                np.testing.assert_array_equal(
                    observed.pe, np.arange(1, len(expected) + 1)
                )
                for name in (
                    "trial",
                    "run",
                    "scan",
                    "onset",
                    "outcome",
                    "ishigh",
                    "RT",
                    "decode",
                ):
                    np.testing.assert_allclose(observed[name], expected[name])
                ev = observed[observed.decode].copy()
                check(ev.outcome.isin([1, 3]).all(), "Nonvalenced trial")
                pe = ev.pe
            else:
                ev = target[target.run == i]
                pe = trial_rows(folder / "trials.tsv", ev).pe
            check(
                mark["scan"] == ev.scan.unique().item()
                and mark["trials"] == (len(observed) if task == "card" else len(ev)),
                "Run mismatch",
            )
            for name in ("mask", "mean_func", "stats/sigmasquareds"):
                a = image(folder / (name + ".nii.gz"), ref)
                common &= np.isfinite(a) & (a > 0)
            runs[task, i] = folder, ev, pe
    check(len(versions) == 1, "Different FILM versions")
    return runs, common


def score(batch, root, sub):
    original, model, ref, masks, coverage = main_rois(batch, sub)
    runs, common = checked_runs(
        batch, root, sub, original, model, ref, ("card", *TASKS)
    )
    common &= np.logical_or.reduce(list(masks.values()))
    # Re-extract the same physical voxels for all six runs, including partial ROIs.
    idx = np.where(common)
    data = {
        key: (patterns(folder, idx, ref, pe), ev)
        for key, (folder, ev, pe) in runs.items()
    }
    results = []
    for roi, m in masks.items():
        keep = m[idx]
        check(keep.sum() > 10, "Insufficient common ROI")
        games = [data["card", i][1] for i in (1, 2)]
        train = [data["card", i][0][:, keep] for i in (1, 2)]
        tests = {
            key: (x[:, keep], ev) for key, (x, ev) in data.items() if key[0] != "card"
        }
        for mode in ("pattern", "mean"):
            results.append(
                dict(
                    subject=sub,
                    roi=roi,
                    mode=mode,
                    voxels=keep.sum(),
                    coverage=coverage[roi] * keep.sum() / m.sum(),
                    **evaluate(train, games, tests, mode == "pattern"),
                )
            )
    return pd.DataFrame(results)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("--behavior", type=Path)
    p.add_argument("--fit", nargs=2)
    p.add_argument("--score")
    args = p.parse_args()
    folder = args.batch.resolve()
    root = folder / "film24"
    if args.behavior:
        labels(folder, args.behavior)
    elif args.fit:
        fit(folder, root, args.fit[0], int(args.fit[1]))
    elif args.score:
        save_table(root / f"{args.score}.tsv", score(folder, root, args.score))
    else:
        p.error("Choose an action")
