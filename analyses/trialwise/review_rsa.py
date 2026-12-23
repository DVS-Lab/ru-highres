"""Matched pooled and cross-run pattern matrices in anatomical and visual regions."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from continuous import targets
from estimates import eligibility, roi_policy
from feat_queue import save_table
from feedback import TASKS, check
from manuscript_rsa import METRICS, by_probability
from pilot import SOURCES, common_rois, one, voxels
from regional import LEVELS, contrasts
from visual_control import trial_rows

VISUAL = "V1V2"


def matrices(a, b):
    # Rows: earlier run in each game; columns: later run. Do not symmetrize.
    levels = np.concatenate([a, b], axis=1).astype(float)
    check(levels.shape[:2] == (2, 8) and levels.ndim == 3, "Invalid levels")
    pair = np.corrcoef(np.vstack(levels))[:8, 8:]
    pooled = np.corrcoef(levels.mean(axis=0))
    check(np.isfinite([pair, pooled]).all(), "Undefined correlation")
    return {"independent": pair, "pooled": pooled}


def support(batch, sub, job):
    refs = batch / "refs"
    stems = [f"{sub}_task-{task}_run-{r:02}" for task in TASKS for r in (1, 2)]
    ref, masks = common_rois(
        job / "derivatives" / sub,
        stems,
        refs,
        one(refs, "*HOSPA*.nii.gz"),
        one(refs, "*xfm.h5"),
    )
    v = batch / "visual-control" / sub
    with np.load(v / "masks.npz") as data:
        np.testing.assert_allclose(ref.affine, data["affine"], atol=1e-4)
        masks[VISUAL] = data[VISUAL]
    vis = pd.read_csv(v / "coverage.tsv", sep="\t").set_index("region").loc[VISUAL]
    check(
        vis.subject == sub and vis.common == masks[VISUAL].sum(), "Visual mask mismatch"
    )
    coverage = {k: roi_policy(job)["coverage"][k] for k in SOURCES}
    coverage[VISUAL] = vis.fraction
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        for k in roi_policy(job)["included"]:
            expected = np.zeros(ref.shape, bool)
            expected[tuple(grid["indices"].T)] = grid[k]
            check(np.array_equal(expected, masks[k]), "Mismatch with released ROI")
    return ref, masks, coverage


def patterns(batch, sub, ref, masks, expanded=None):
    union = np.logical_or.reduce(list(masks.values()))
    good = np.ones(int(union.sum()), bool)
    result = {}
    root = batch / "feat-lsa" if expanded is None else expanded
    for task in TASKS:
        table = targets(batch, sub, task)
        if task == "informative":
            schedule, _ = by_probability(table)
            table = table.assign(scheduled=schedule.legacy_level)
        else:
            table = table.assign(scheduled=table.legacy_level)
        for r in (1, 2):
            folder = root / sub / f"{task}_{r}.feat"
            mark = json.loads((folder / "checked.json").read_text())
            if expanded is not None:
                check(mark["realignment_terms"] == 24, "Expected expanded motion")
            rows = table[table.run == r]
            check(
                (
                    mark["subject"],
                    mark["task"],
                    mark["run"],
                    mark["scan"],
                    mark["trials"],
                )
                == (sub, task, r, rows.scan.iloc[0], len(rows)),
                "Unexpected trial fit",
            )
            pe = trial_rows(folder / "trials.tsv", rows).pe
            mean = voxels(folder / "mean_func.nii.gz", ref)[union]
            good &= (
                (voxels(folder / "mask.nii.gz", ref)[union] > 0)
                & (mean > 0)
                & (voxels(folder / "stats/sigmasquareds.nii.gz", ref)[union] > 0)
            )
            values = np.stack(
                [voxels(folder / "stats" / f"pe{i}.nii.gz", ref)[union] for i in pe]
            )
            values = 100 * values / np.where(mean > 0, mean, 1)
            for scheme, col in [
                ("count_rank", "legacy_level"),
                ("programmed", "scheduled"),
            ]:
                check(set(rows[col]) == set(LEVELS), "Missing level")
                result[scheme, task, r] = np.stack(
                    [values[rows[col] == k].mean(0) for k in LEVELS]
                )
    return result, {name: mask[union] & good for name, mask in masks.items()}


def participant(sub, batch, maps, expanded=None):
    job = batch / "jobs" / sub
    check(eligibility(job) == "ready", "Held preprocessing")
    ref, masks, coverage = support(batch, sub, job)
    levels, selected = patterns(batch, sub, ref, masks, expanded)
    records = []

    def add(name, scheme, a, b, frac):
        stats = contrasts(a, b)
        check(np.isfinite(list(stats.values())).all(), "Invalid pattern contrast")
        cells = {
            f"{kind}_{i}_{j}": val
            for kind, m in matrices(a, b).items()
            for (i, j), val in np.ndenumerate(m)
        }
        records.append(
            dict(
                subject=sub,
                roi=name,
                model=scheme,
                coverage=frac,
                masked_voxels=masks[name].sum() if scheme != "archive" else np.nan,
                voxels=a.shape[-1],
                **stats,
                **cells,
            )
        )

    for roi, idx in selected.items():
        check(
            idx.sum() >= 10
            and idx.sum() >= (0.99 if roi == VISUAL else 1) * masks[roi].sum(),
            f"Inspect missing FEAT voxels: {sub} {roi} {idx.sum()}/{masks[roi].sum()}",
        )
        for scheme in ("programmed", "count_rank"):
            a, b = [
                np.stack([levels[scheme, task, r][:, idx] for r in (1, 2)])
                for task in TASKS
            ]
            add(roi, scheme, a, b, coverage[roi] * (idx.sum() / masks[roi].sum()))
    # Newly recovered participants have corrected fits but no archived first levels.
    if maps is None:
        return records
    with np.load(maps / f"{sub}.npz") as data:
        for roi in SOURCES:
            add(
                roi,
                "archive",
                data["points"][1:, :, data[roi]],
                data["letters_other"][1:, :, data[roi]],
                np.nan,
            )
    print(sub, "complete", flush=True)
    return records


def run(batch, maps, out, workers):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Unexpected sample")
    out.mkdir(mode=0o700)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(partial(participant, batch=batch, maps=maps), subjects)
        frame = pd.DataFrame([row for part in results for row in part])
    keys = ["subject", "model", "roi"]
    eligible = frame[
        (frame.roi != VISUAL) & ((frame.coverage >= 0.8) | (frame.model == "archive"))
    ]
    reference = pd.read_csv(batch / "manuscript/matched_rsa.tsv", sep="\t")
    obs = eligible.set_index(keys).sort_index()
    ref = reference.set_index(keys).sort_index()
    check(
        obs.index.is_unique and obs.index.equals(ref.index), "Released sample mismatch"
    )
    np.testing.assert_allclose(obs[METRICS], ref[METRICS], atol=2e-6, rtol=0)
    save_table(out / "participants.tsv", frame)
    print("Verified against previous analysis inputs:", len(ref), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["batch", "maps", "out"]:
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
