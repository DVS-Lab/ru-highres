"""One-participant, run-held-out feedback prediction on corrected T1w grids."""

import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.stats import gamma
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feedback import TASKS, check, trials

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fieldmap_pilot"))
from compare import one, voxels  # noqa: E402
from roi_audit import SOURCES, load_rois, map_rois, read_bridge  # noqa: E402

MOTION = [f"{kind}_{axis}" for kind in ("trans", "rot") for axis in "xyz"]
FD = "framewise_displacement"


def responses(times, onsets, durations):
    """Integrated double-gamma response to a unit-height boxcar per event."""

    def integral(t):
        return (6 * gamma.cdf(t, 6) - gamma.cdf(t, 16)) / 5

    elapsed = times[:, None] - np.asarray(onsets)
    return integral(elapsed) - integral(elapsed - np.asarray(durations))


def nuisance(path, *, volumes=326):
    info = json.loads(path.with_suffix(".json").read_text())
    table = pd.read_csv(path, sep="\t")
    components = [f"a_comp_cor_{i:02d}" for i in range(6)]
    check(
        all(info[k]["Mask"] == "combined" and info[k]["Retained"] for k in components),
        "Review aCompCor selection",
    )
    extra = [
        k for k in table if k.startswith(("cosine", "non_steady_state_outlier", "motion_outlier"))
    ]
    check(any(k.startswith("cosine") for k in extra), "Missing drift regressors")
    table.loc[0, FD] = 0
    cols = MOTION + [FD] + components + extra
    values = table[cols].to_numpy(float)
    check(len(table) == volumes and np.isfinite(values).all(), "Invalid confounds")
    return values, table[FD].to_numpy(), cols


def regressors_for_run(events, times, confounds):
    hit = events.outcome.notna()
    fb = events[hit]
    regressors = responses(times, fb.onset, fb.duration)
    shared = [np.ones(len(times)), *confounds.T]
    for group in (fb, events[~hit]):
        if len(group):
            shared.append(responses(times, group.choice_onset, group.choice_duration).sum(axis=1))
    return regressors, shared


def lss(events, times, confounds, signal):
    """Least squares separate: one target vs all other feedback in this run."""
    regressors, shared = regressors_for_run(events, times, confounds)
    # Span(target, other) = span(target, total). Project shared terms out once.
    shared.append(regressors.sum(axis=1))
    design = np.column_stack(shared)
    u, s, _ = np.linalg.svd(design, full_matrices=False)
    rank = int((s > s[0] * 1e-10).sum())
    check(rank + 1 < len(times) and regressors.shape[1] > 1, "No residual degrees of freedom")
    u = u[:, :rank]
    residual = regressors - u @ (u.T @ regressors)
    norms = (residual**2).sum(axis=0)
    check(norms.min() > 1e-8, "Non-estimable feedback trial")
    # Target coefficient of the reparameterized model is target minus other.
    diff = (residual.T @ signal) / norms[:, None]
    total_weights = np.linalg.pinv(design, rcond=1e-10)[-1]
    check(np.linalg.matrix_rank(design[:, :-1]) == rank - 1, "Feedback sum is confounded")
    beta = total_weights @ signal + (1 - total_weights @ regressors)[:, None] * diff
    check(np.isfinite(beta).all(), "Nonfinite trial estimates")
    return beta, dict(
        rank=rank + 1, residual_df=len(times) - rank - 1, min_target_ss=float(norms.min())
    )


def predict(train, test, y):
    # Equal average kernel scale for blocks with different voxel counts.
    model = make_pipeline(StandardScaler(), Ridge(alpha=train.shape[1], solver="cholesky"))
    return model.fit(train, y).predict(test)


def decode(rows, patterns, target):
    """Predict only the residual over a fixed within-task nuisance model."""
    order = rows.trial.to_numpy() / 40
    controls = [order, order**2, rows.rt, rows.fd, rows.exposure]
    controls.extend((rows.deck == d).astype(float) for d in (1, 2, 3))
    if target in ("points", "rpe"):
        # Point magnitude is inseparable from digit identity. Control identity for RPE.
        if target == "rpe":
            controls.extend((rows.points == k).astype(float) for k in (1, 2, 3, 4))
    else:
        controls.extend((rows.outcome == letter).astype(float) for letter in "DKXZ")
    X = np.column_stack(controls)
    y = rows[target].to_numpy(float)
    check(np.isfinite(X).all() and np.isfinite(y).all(), "Invalid trial covariates")
    folds = []
    for run in (1, 2):
        test = (rows.run == run).to_numpy()
        train = ~test
        check(np.std(y[train]) > 0 and np.std(y[test]) > 0, "Constant target")
        baseline = predict(X[train], X, y[train])
        # Residualize both sides with nuisance models fitted only on training rows.
        residual = patterns - predict(X[train], X, patterns[train])
        effect = predict(residual[train], residual[test], y[train] - baseline[train])
        error = y[test] - baseline[test]
        mse0 = float(np.mean(error**2))
        mse1 = float(np.mean((error - effect) ** 2))
        folds.append(
            dict(
                test_run=run,
                n=int(test.sum()),
                baseline_mse=mse0,
                augmented_mse=mse1,
                delta_mse=mse0 - mse1,
            )
        )
    return folds


def common_rois(p, stems, masks, atlas, bridge, included=SOURCES):
    func = p / "func"
    first = func / (stems[0] + "_space-T1w_desc-brain_mask.nii.gz")
    ref = nib.load(first)
    mni = sitk.ReadTransform(str(one(p / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    labels = map_rois(
        load_rois(masks, atlas), sitk.ReadImage(str(first)), [mni], read_bridge(bridge)
    )
    common = np.logical_and.reduce(
        [voxels(func / (stem + "_space-T1w_desc-brain_mask.nii.gz"), ref) > 0 for stem in stems]
    )
    regions = {name: labels[name] & common for name in included}
    check(all(r.any() for r in regions.values()), "Empty common ROI")
    return ref, regions


def run_data(func, stem, ref, mask):
    base = func / (stem + "_space-T1w_desc-preproc_bold")
    meta = json.loads(Path(str(base) + ".json").read_text())
    image = nib.load(str(base) + ".nii.gz")
    check(
        image.shape == (*ref.shape, 326)
        and np.allclose(image.affine, ref.affine, atol=1e-4)
        and meta["SliceTimingCorrected"]
        and meta["RepetitionTime"] == 2
        and 0 <= meta["StartTime"] < 2
        and np.isclose(image.header.get_zooms()[3], 2),
        "Check BOLD space or timing",
    )
    times = meta["StartTime"] + np.arange(326) * 2
    conf, fd, names = nuisance(func / (stem + "_desc-confounds_timeseries.tsv"))
    signal = image.get_fdata(dtype=np.float32, caching="unchanged")[mask].T.astype(float)
    check(np.isfinite(signal).all() and (signal.mean(axis=0) > 0).all(), "Invalid ROI series")
    signal = 100 * (signal / signal.mean(axis=0) - 1)
    return times, conf, fd, names, signal


def fit_run(func, stem, events, ref, mask):
    times, conf, fd, names, signal = run_data(func, stem, ref, mask)
    beta, stats = lss(events, times, conf, signal)
    observed = events.dropna(subset=["outcome"]).copy()
    observed["fd"] = [fd[(times >= t) & (times < t + 8)].mean() for t in observed.onset]
    return beta, observed, dict(stats, confounds=names, start=float(times[0]))


def pilot(p, bids, masks, atlas, bridge, out):
    out.mkdir(mode=0o700)
    stems = {(task, run): f"{p.name}_task-{task}_run-{run:02d}" for task in TASKS for run in (1, 2)}
    ref, regions = common_rois(p, list(stems.values()), masks, atlas, bridge)
    union = np.logical_or.reduce(list(regions.values()))
    selected = {k: v[union] for k, v in regions.items()}
    np.savez_compressed(out / "grid.npz", indices=np.argwhere(union), affine=ref.affine, **selected)
    report = {
        "common_voxels": {k: int(v.sum()) for k, v in selected.items()},
        "runs": {},
        "folds": {},
    }
    for task in TASKS:
        df = trials(bids / p.name, task)
        blocks = []
        tables = []
        for run in (1, 2):
            b, rows, qc = fit_run(p / "func", stems[task, run], df[df.run == run], ref, union)
            blocks.append(b)
            tables.append(rows)
            report["runs"][f"{task}_{run}"] = dict(qc, trials=len(rows))
        patterns = np.vstack(blocks)
        data = pd.concat(tables, ignore_index=True)
        np.save(out / f"{task}_betas.npy", patterns, allow_pickle=False)
        data.to_csv(out / f"{task}_events.tsv", sep="\t", index=False, na_rep="n/a")
        targets = ["points", "rpe"] if task == "affective" else ["surprise_bits", "update_bits"]
        for target in targets:
            report["folds"][target] = {}
            for name, keep in selected.items():
                x = patterns[:, keep]
                x = x - x.mean(axis=1, keepdims=True)
                report["folds"][target][name] = decode(data, x, target)
    (out / "qc.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["p", "bids", "masks", "atlas", "bridge", "out"]:
        parser.add_argument(key, type=Path)
    pilot(**vars(parser.parse_args()))
