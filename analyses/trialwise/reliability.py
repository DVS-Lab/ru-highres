"""Audit saved LS-S betas and measure within-person, cross-run repeatability."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from estimates import eligibility, grid_rois
from feedback import TASKS, check, trials
from pilot import responses, run_data


def correlation(x, y):
    x = x.ravel() - x.mean()
    y = y.ravel() - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(scale) or scale == 0:
        return np.nan
    return float(x @ y / scale)


def metrics(levels):
    """levels: two runs x four ordered levels x voxels."""
    check(levels.shape[:2] == (2, 4) and np.isfinite(levels).all(), "Invalid levels")
    spatial = levels - levels.mean(axis=2, keepdims=True)
    centered = spatial - spatial.mean(axis=1, keepdims=True)
    distances = np.array([pdist(run, "correlation") for run in levels])
    return dict(
        mean_r=correlation(*levels.mean(axis=1)),
        centered_r=correlation(*centered),
        slope_r=correlation(*(np.array([-3, -1, 1, 3]) @ spatial)),
        rdm_rho=correlation(*rankdata(distances, axis=1)),
    )


def audit_run(events, times, conf, names, signal, saved, joint, prefix):
    """Independent, literal target-vs-others OLS, plus a separate LS-A comparison."""
    hit = events.outcome.notna()
    obs = events[hit]
    check(np.allclose(obs.choice_duration, obs.rt, atol=1e-5), "Decision is not RT")
    outcomes = responses(times, obs.onset, obs.duration)
    terms = {}
    for name, rows in [("decisions", obs), ("misses", events[~hit])]:
        if len(rows):
            terms[name] = responses(times, rows.choice_onset, rows.choice_duration).sum(axis=1)
    terms["intercept"] = np.ones(len(times))
    terms.update(zip(names, conf.T, strict=True))
    shared = np.column_stack(list(terms.values()))
    weights = []
    vifs = []
    for i, trial in enumerate(obs.trial):
        target = outcomes[:, i]
        other = np.delete(outcomes, i, axis=1).sum(axis=1)
        x = np.column_stack([target, other, shared])
        # Only the target row of the OLS inverse is needed for each voxel.
        w = np.linalg.pinv(x, rcond=1e-10)[0]
        weights.append(w)
        vifs.append(float(np.sum((target - target.mean()) ** 2) * (w @ w)))
        if i == 0:
            pd.DataFrame(x, columns=[f"target_{trial}", "other_outcomes", *terms]).to_csv(
                f"{prefix}_lss.tsv", sep="\t", index=False
            )
    explicit = np.stack(weights) @ signal
    np.testing.assert_allclose(explicit, saved, atol=1e-7, rtol=1e-6)
    code = obs.legacy_level.to_numpy()[:, None] == np.arange(1, 5)
    check(code.sum() == len(obs) and code.any(axis=0).all(), "Invalid levels")
    level_design = np.column_stack([outcomes @ code, shared])
    np.testing.assert_allclose(
        (np.linalg.pinv(level_design, rcond=1e-10)[:4] @ signal), joint, atol=1e-7, rtol=1e-6
    )
    all_x = np.column_stack([outcomes, shared])
    inv = np.linalg.pinv(all_x, rcond=1e-10)[: len(obs)]
    np.testing.assert_allclose(inv @ all_x, np.eye(len(obs), all_x.shape[1]), atol=1e-7)
    check(np.linalg.matrix_rank(all_x) < len(times), "No LS-A residual degrees of freedom")
    lsa = inv @ signal
    check(np.isfinite(lsa).all(), "Invalid LS-A coefficients")
    np.save(f"{prefix}_lsa_betas.npy", lsa, allow_pickle=False)
    ss = ((outcomes - outcomes.mean(axis=0)) ** 2).sum(axis=0)
    pd.DataFrame(
        dict(
            trial=obs.trial.to_numpy(),
            onset=obs.onset.to_numpy(),
            gap_s=obs.onset.diff().to_numpy(),
            lsa_vif=ss * (inv**2).sum(axis=1),
            lss_vif=vifs,
        )
    ).to_csv(f"{prefix}_diagnostics.tsv", sep="\t", index=False, na_rep="n/a")
    pd.DataFrame(all_x, columns=[f"outcome_{i}" for i in obs.trial] + list(terms)).to_csv(
        f"{prefix}_lsa.tsv", sep="\t", index=False
    )
    events[["trial", "choice_onset", "choice_duration", "onset", "duration"]].to_csv(
        f"{prefix}_timing.tsv", sep="\t", index=False
    )
    summary = dict(
        n=len(obs),
        target=int(obs.trial.iloc[0]),
        start=times[0],
        lss_columns=len(terms) + 2,
        lsa_columns=all_x.shape[1],
        max_abs_error=float(np.max(np.abs(explicit - saved))),
        max_target_vif=max(vifs),
    )
    return dict(
        joint=joint,
        lss=code.T @ saved / code.sum(axis=0)[:, None],
        lsa=code.T @ lsa / code.sum(axis=0)[:, None],
    ), summary


def measure(batch, sub, out):
    job = batch / "jobs" / sub
    check(eligibility(job) == "ready", "Not QC passed")
    src = batch / "first-level/results" / sub
    qc = json.loads((src / "qc.json").read_text())
    func = job / "derivatives" / sub / "func"
    grid = np.load(src / "grid.npz")
    mask = np.zeros(tuple(grid["shape"]), bool)
    mask[tuple(grid["indices"].T)] = True
    check(np.array_equal(grid["indices"], np.argwhere(mask)), "Wrong voxel order")
    reference = nib.Nifti1Image(mask.astype(np.uint8), grid["affine"])
    records = []
    audits = {}
    for task in TASKS:
        events = trials(job / "pilot/input" / sub, task)
        table = pd.read_csv(src / f"{task}_events.tsv", sep="\t", dtype={"outcome": str})
        hits = events[events.outcome.notna()]
        check(
            np.array_equal(table.beta_row, np.arange(len(hits)))
            and np.array_equal(table.outcome, hits.outcome)
            and all(
                np.allclose(table[k], hits[k]) for k in ("run", "trial", "onset", "legacy_level")
            ),
            "Misaligned trial rows",
        )
        betas = np.load(src / f"{task}_betas.npy")
        joint = np.load(src / f"{task}_conditions.npy")
        fits = []
        for run in (1, 2):
            key = f"{task}_{run}"
            stem = f"{sub}_task-{task}_run-{run:02}"
            times, conf, _, names, signal = run_data(func, stem, reference, mask)
            check(names == qc["runs"][key]["confounds"], "Inconsistent confounds")
            fit, audits[key] = audit_run(
                events[events.run == run],
                times,
                conf,
                names,
                signal,
                betas[table.run == run],
                joint[run - 1],
                out / key,
            )
            fits.append(fit)
        for method in fits[0]:
            levels = np.stack([fit[method] for fit in fits])
            for roi in grid_rois(grid):
                vox = grid[roi]
                check(vox.sum() == qc["common_voxels"][roi], "Mismatched coverage")
                records.append(
                    dict(
                        subject=sub,
                        task=task,
                        model=method,
                        roi=roi,
                        voxels=vox.sum(),
                        **metrics(levels[:, :, vox]),
                    )
                )
    pd.DataFrame(records).to_csv(out / "scores.tsv", sep="\t", index=False, na_rep="n/a")
    (out / "audit.json").write_text(json.dumps(audits, indent=2, allow_nan=False) + "\n")


def follow(batch, watch):
    first = batch / "first-level"
    root = first / "reliability"
    root.mkdir(exist_ok=True, mode=0o700)
    subjects = json.loads((batch / "participants.json").read_text())
    failures = set()
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = (first / "logs/queue.exit").exists()
            states = json.loads((first / "status.json").read_text())
            check(set(states) == set(subjects), "Wrong first-level cohort")
            tables = []
            for sub in subjects:
                if states[sub] != "complete" or sub in failures:
                    continue
                dest = root / sub
                if not dest.exists():
                    try:
                        print(time.ctime(), sub, "auditing", flush=True)
                        with tempfile.TemporaryDirectory(dir=root) as temp:
                            staging = Path(temp) / "results"
                            staging.mkdir()
                            measure(batch, sub, staging)
                            staging.rename(dest)
                        print(time.ctime(), sub, "complete", flush=True)
                    except Exception:
                        traceback.print_exc()
                        failures.add(sub)
                        continue
                tables.append(pd.read_csv(dest / "scores.tsv", sep="\t"))
            if tables:
                tmp = root / "scores.tmp"
                pd.concat(tables).to_csv(tmp, sep="\t", index=False, na_rep="n/a")
                tmp.replace(root / "scores.tsv")
            if not watch or ended or not set(states.values()) & {"ready", "waiting", "estimating"}:
                return int(bool(failures))
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--watch", action="store_true")
    raise SystemExit(follow(**vars(parser.parse_args())))
