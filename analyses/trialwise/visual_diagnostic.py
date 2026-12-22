"""Trace signed visual feedback estimates to the design and the measured time courses."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import loadmat

from estimates import eligibility
from feat_queue import save_table
from feedback import TASKS, check, trials
from pilot import responses, run_data
from reliability import correlation
from visual_checks import PEAK
from visual_control import publish, ready, trial_rows


def fit(x, y):
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
    check(rank == x.shape[1] and np.isfinite(beta).all(), "Non-estimable diagnostic")
    return beta


def fir(times, onsets, lags):
    # Linear interpolation between two-second lag bins for off-grid onsets.
    delta = times[:, None] - np.asarray(onsets)[None, :]
    return np.maximum(0, 1 - np.abs(delta[:, :, None] - lags) / 2).sum(axis=1)


def diagnose(times, events, design, y):
    hit = events.dropna(subset=["outcome"])
    n = len(hit)
    x = design.to_numpy()
    np.testing.assert_allclose(x[:, :n], responses(times, hit.onset, hit.duration), atol=1e-7)
    check(design.columns[n] == "decisions", "Unexpected design")
    dec = x[:, n]
    fb = x[:, :n].sum(axis=1)
    nuisance = design.iloc[:, n + 1 :]
    beta = fit(x, y)[:n] * PEAK
    pooled = fit(np.column_stack([fb, dec, nuisance]), y)
    out = dict(
        lsa=beta.mean(),
        pooled=pooled[0] * PEAK,
        decision=pooled[1] * PEAK,
        positive_fraction=(beta > 0).mean(),
        first_half=beta[hit.trial <= 20].mean(),
        second_half=beta[hit.trial > 20].mean(),
        trial_median=np.median(beta),
        loo_min=(beta.sum() - beta.max()) / (n - 1),
        loo_max=(beta.sum() - beta.min()) / (n - 1),
        decision_feedback_r=np.corrcoef(fb, dec)[0, 1],
    )
    reduced = nuisance.loc[:, ~nuisance.columns.str.startswith("a_comp_cor")]
    drift = nuisance.loc[:, nuisance.columns.str.startswith(("cosine", "intercept", "misses"))]
    fixed = responses(times, hit.choice_onset, np.ones(n)).sum(axis=1)
    extra = responses(times, hit.choice_onset, hit.rt + 0.75).sum(axis=1)
    for key, other in {
        "no_decision": nuisance,
        "no_compcor": np.column_stack([dec, reduced]),
        "drift_only": np.column_stack([dec, drift]),
        "fixed_decision": np.column_stack([fixed, nuisance]),
        "extended_decision": np.column_stack([extra, nuisance]),
    }.items():
        out[key] = fit(np.column_stack([fb, other]), y)[0] * PEAK
    lags = np.arange(0, 16, 2)
    bins = np.column_stack([fir(times, hit.choice_onset, lags), fir(times, hit.onset, lags)])
    # Keep the original miss, motion, physiological and drift regressors.
    response = fit(np.column_stack([bins, nuisance]), y)[: bins.shape[1]]
    curves = pd.DataFrame(
        dict(lag=lags, choice=response[: len(lags)], feedback=response[len(lags) :])
    )
    shifts = []
    null = y - nuisance.to_numpy() @ fit(nuisance.to_numpy(), y)
    for offset in range(-6, 7):
        a = responses(times - offset, hit.onset, hit.duration).sum(axis=1)
        b = responses(times - offset, hit.choice_onset, hit.rt).sum(axis=1)
        model = np.column_stack([a, b, nuisance])
        coeff = fit(model, y)
        shifts.append(
            dict(
                offset=offset,
                feedback=coeff[0] * PEAK,
                decision=coeff[1] * PEAK,
                partial_r2=1 - np.sum((y - model @ coeff) ** 2) / np.sum(null**2),
            )
        )
    return out, curves, pd.DataFrame(shifts)


def verify_log(path, events):
    log = loadmat(path, simplify_cells=True)
    choice, feedback = [], []
    for trial, row in zip(log["data"], events.itertuples(), strict=True):
        choice.append(abs(trial["decisionphase_onset"] - row.choice_onset))
        if not trial["deckchoice"]:
            check(pd.isna(row.outcome), "Miss mismatch")
            continue
        check(
            trial["deckchoice"] == row.deck and str(trial["choice"]) == row.outcome,
            "Label mismatch",
        )
        feedback.append(abs(trial["feedback_onset"] - row.onset))
    check(max(choice + feedback) <= 0.001, "Task log timing mismatch")
    stamp = log["__header__"].decode().split("Created on:")[-1].strip()
    end = datetime.strptime(stamp, "%a %b %d %H:%M:%S %Y")
    start = end.hour * 3600 + end.minute * 60 + end.second - log["run_time"]
    return dict(max_error_ms=1000 * max(choice + feedback), duration_s=log["run_time"]), start


def scan_clock(batch, sub, stem):
    folder = batch.parent / "converted" / sub
    items = json.loads((folder / "manifest.json").read_text())
    (item,) = (r for r in items if r.get("stem") == stem + "_bold")
    meta = json.loads((folder / item["image"]).with_suffix("").with_suffix(".json").read_text())
    t = datetime.strptime(meta["AcquisitionTime"], "%H:%M:%S.%f")
    return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6


def spatial(data, visual, design, n):
    # Aggregate comparison with the rest of the slab, not a physiological correction.
    x = design.to_numpy()
    model = np.column_stack([x[:, :n].sum(axis=1), x[:, n:]])
    fb, dec = (np.linalg.pinv(model)[:2] @ data) * PEAK
    rest = data[:, ~visual].mean(axis=1)
    area = data[:, visual].mean(axis=1)
    partial = fit(np.column_stack([model, rest]), area)[0] * PEAK
    return dict(
        rest_feedback=fb[~visual].mean(),
        rest_decision=dec[~visual].mean(),
        visual_rest_r=correlation(area, rest),
        with_rest=partial,
        positive_voxels=np.mean(fb[visual] > 0),
    ), (fb[visual], dec[visual])


def analyze(batch, sub, behavior, out):
    job = batch / "jobs" / sub
    check(eligibility(job) == "ready", "Not QC passed")
    func = job / "derivatives" / sub / "func"
    masks = np.load(batch / "visual-control" / sub / "masks.npz")
    ref = nib.Nifti1Image(masks["V1V2"].astype(np.uint8), masks["affine"])
    first = batch / "first-level"
    folder = behavior / sub.removeprefix("sub-")
    results, curves, shifts, maps = [], [], [], {}
    common = np.logical_and.reduce(
        [
            nib.load(batch / "feat-lsa" / sub / f"{t}_{i}.feat/mask.nii.gz").get_fdata() > 0
            for t in TASKS
            for i in (1, 2)
        ]
    )
    check(common[masks["V1V2"] | masks["pole"]].all(), "Check visual mask coverage")
    for task in TASKS:
        check(ready(batch, sub, task), "Missing FEAT pair")
        table = trials(job / "pilot/input" / sub, task)
        saved = pd.read_csv(first / "results" / sub / f"{task}_events.tsv", sep="\t")
        checks = pd.read_csv(
            batch / "visual-checks" / sub / task / "checks.tsv", sep="\t"
        ).set_index("region")
        for run in [1, 2]:
            key = f"{task}_{run}"
            feat = batch / "feat-lsa" / sub / f"{key}.feat"
            rows = table[table.run == run]
            events = saved[saved.run == run]
            trial_rows(feat / "trials.tsv", events)
            scan = int(events.scan.iloc[0])
            log = folder / f"{folder.name}_{task[:3]}feedback_{scan}.mat"
            audit, start = verify_log(log, rows)
            stem = f"{sub}_task-{task}_run-{run:02}"
            design = pd.read_csv(first / "reliability" / sub / f"{key}_lsa.tsv", sep="\t")
            conf = pd.read_csv(func / f"{stem}_desc-confounds_timeseries.tsv", sep="\t")
            delta = start - scan_clock(batch, sub, stem)
            times, _, fd, _, data = run_data(func, stem, ref, common)
            outside, maps[scan] = spatial(data, masks["V1V2"][common], design, len(events))
            for region in ("V1V2", "pole"):
                mask = masks[region][common]
                check(mask.sum() == checks.loc[region, "features"], "Review mask selection")
                y = data[:, mask].mean(axis=1)
                tsnr = np.median(100 / data[:, mask].std(axis=0))
                summary, curve, shift = diagnose(times, rows, design, y)
                keys = dict(task=task, run=run, scan=scan, region=region)
                results.append(
                    dict(
                        **keys,
                        **audit,
                        **summary,
                        **(outside if region == "V1V2" else {}),
                        clock_delta=delta,
                        mean_fd=fd.mean(),
                        max_fd=fd.max(),
                        max_std_dvars=conf.std_dvars.max(),
                        median_tsnr=tsnr,
                        film=checks.loc[region, f"peak_{run}"],
                    )
                )
                curves.append(curve.assign(**keys))
                shifts.append(shift.assign(**keys))
    frame = pd.DataFrame(results)
    deltas = frame.pop("clock_delta")
    frame["relative_clock_s"] = (deltas - deltas[frame.scan == 1].iloc[0] + 43200) % 86400 - 43200
    save_table(out / "diagnostic.tsv", frame)
    links = []
    for scan, pair in maps.items():
        others = [v for k, v in maps.items() if k != scan]
        links.append(
            dict(
                scan=scan,
                feedback=correlation(pair[0], np.mean([p[0] for p in others], axis=0)),
                decision=correlation(pair[1], np.mean([p[1] for p in others], axis=0)),
            )
        )
    save_table(out / "map_similarity.tsv", pd.DataFrame(links))
    for name, frames in [("curves", curves), ("offsets", shifts)]:
        save_table(out / f"{name}.tsv", pd.concat(frames, ignore_index=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("sub")
    parser.add_argument("behavior", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    publish(
        args.out,
        analyze,
        args.batch,
        args.sub,
        args.behavior,
    )
