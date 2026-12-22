"""Exploratory cross-run searchlights on checked, unsmoothed FILM trial estimates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

import nibabel as nib
import numpy as np

from continuous import controls, targets
from estimates import eligibility
from feat_lsa import image
from feedback import TASKS, check
from information_levels import add_frequency
from visual_control import publish, ready, trial_rows

RADIUS_MM = 4.0
NAMES = {
    "affective": ("points",),
    "informative": ("programmed", "surprise_bits", "shift_pp", "unique_shift_pp"),
}


def label_set(rows, task):
    if task == "informative":
        rows = add_frequency(rows)
    values, projectors, retained = [], [], {}
    for name in NAMES[task]:
        key = "shift_pp" if name == "unique_shift_pp" else name
        y = rows[key].to_numpy(dtype=float)
        x = controls(rows, key, "feedback", True)
        if task == "informative":
            x = np.column_stack([x, np.log1p(rows.exposure)])
        if name == "unique_shift_pp":
            x = np.column_stack([x, rows.programmed, rows.surprise_bits])
        p = np.eye(len(rows)) - x @ np.linalg.pinv(x, rcond=1e-10)
        residual = p @ y
        fraction = float(np.sum(residual**2) / np.sum((y - y.mean()) ** 2))
        check(np.trace(p) >= 5 and fraction > 1e-6, "Insufficient residual target variation")
        retained[name] = fraction
        values.append(residual / np.linalg.norm(residual))
        projectors.append(p)
    return np.stack(values, axis=1), np.stack(projectors), retained


def offsets(affine):
    matrix = affine[:3, :3]
    bound = int(np.ceil(RADIUS_MM / np.linalg.svd(matrix, compute_uv=False).min()))
    delta = np.indices((2 * bound + 1,) * 3).reshape(3, -1).T - bound
    return delta[np.linalg.norm(delta @ matrix.T, axis=1) <= RADIUS_MM + 1e-6]


def neighborhoods(mask, affine, chunk=192):
    delta = offsets(affine)
    extent = np.max(np.abs(delta), axis=0)
    coords = np.argwhere(mask)
    lookup = np.full(mask.shape + 2 * extent, -1, dtype=np.int32)
    lookup[tuple((coords + extent).T)] = np.arange(len(coords))
    for first in range(0, len(coords), chunk):
        centers = coords[first : first + chunk]
        nearby = centers[:, None, :] + extent + delta
        ids = lookup[tuple(np.moveaxis(nearby, 2, 0))]
        keep = (ids >= 0).sum(1) * 2 >= len(delta)
        if keep.any():
            yield centers[keep], ids[keep]


def local_patterns(images, ids):
    # Invalid neighbors are zeroed both before and after spatial centering.
    valid = ids >= 0
    x = images[ids].astype(float)
    x[~valid] = 0
    x -= x.sum(1, keepdims=True) / valid.sum(1)[:, None, None]
    x[~valid] = 0
    return x.transpose(0, 2, 1)


def predict(train, test, y, count):
    # Fixed ridge, dual form. Learn center and scale from training voxels only.
    center = train.mean(axis=1, keepdims=True)
    sd = train.std(axis=1, keepdims=True)
    sd[sd < 1e-10] = 1
    a = (train - center) / sd
    b = (test - center) / sd
    at = a.swapaxes(1, 2)
    gram = a @ at
    penalty = np.eye(a.shape[1]) * count[:, None, None]
    alpha = np.linalg.solve(gram + penalty, np.broadcast_to(y, (len(a), *y.shape)))
    return b @ (at @ alpha)


def search(patterns, labels, mask, affine):
    result = np.full((*mask.shape, 2, labels[0][0].shape[1]), np.nan, dtype=np.float32)
    sizes = np.zeros(mask.shape, dtype=np.int16)
    for centers, ids in neighborhoods(mask, affine):
        idx = tuple(centers.T)
        counts = (ids >= 0).sum(1)
        sizes[idx] = counts
        blocks = [local_patterns(x, ids) for x in patterns]
        for i in (0, 1):
            pred = predict(blocks[i], blocks[1 - i], labels[i][0], counts)
            # Held-out nuisance projection is used only for scoring, never in the fit.
            y, projectors, _ = labels[1 - i]
            pred = np.einsum("kij,bjk->bik", projectors, pred, optimize=True)
            scale = np.linalg.norm(pred, axis=1)
            check(np.all(scale > 0), "Constant prediction")
            result[idx + (i,)] = (pred * y).sum(axis=1) / scale
    check((sizes > 0).any() and np.isfinite(result[sizes > 0]).all(), "No valid searchlights")
    return result, sizes


def analyze(batch, sub, task, out):
    check(eligibility(batch / "jobs" / sub) == "ready", "QC hold")
    table = targets(batch, sub, task)
    paths = [batch / "feat-lsa" / sub / f"{task}_{r}.feat" for r in (1, 2)]
    ref = nib.load(paths[0] / "mask.nii.gz")
    common = np.ones(ref.shape, dtype=bool)
    events = []
    means = []
    for r, path in enumerate(paths, 1):
        rows = table[table.run == r]
        record = json.loads((path / "checked.json").read_text())
        check(
            (record["subject"], record["task"], record["run"], record["trials"])
            == (sub, task, r, len(rows)),
            "FEAT marker mismatch",
        )
        trial_rows(path / "trials.tsv", rows)
        events.append(rows)
        means.append(image(path / "mean_func.nii.gz", ref))
        common &= (
            (image(path / "mask.nii.gz", ref) > 0)
            & (means[-1] > 0)
            & (image(path / "stats/sigmasquareds.nii.gz", ref) > 0)
        )
    labels = [label_set(rows, task) for rows in events]
    patterns = []
    for path, mean, rows in zip(paths, means, events, strict=True):
        data = np.stack(
            [
                100 * image(path / f"stats/pe{i}.nii.gz", ref)[common] / mean[common]
                for i in range(1, len(rows) + 1)
            ],
            axis=1,
        )
        check(np.isfinite(data).all(), "Nonfinite trial map")
        patterns.append(data)
    scores, sizes = search(patterns, labels, common, ref.affine)
    nib.save(nib.Nifti1Image(sizes, ref.affine), out / "neighbors.nii.gz")
    for k, name in enumerate(NAMES[task]):
        for suffix, a in [
            ("test2", scores[..., 0, k]),
            ("test1", scores[..., 1, k]),
            ("mean", scores[..., k].mean(axis=3)),
        ]:
            nib.save(nib.Nifti1Image(a, ref.affine), out / f"{name}_{suffix}_r.nii.gz")
    audit = dict(
        subject=sub,
        task=task,
        radius_mm=RADIUS_MM,
        full_size=len(offsets(ref.affine)),
        centers=int((sizes > 0).sum()),
        common=int(common.sum()),
        retained=[item[2] for item in labels],
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(time.ctime(), sub, task, audit["centers"], flush=True)


def follow(batch, out, workers, watch):
    check(1 <= workers <= 4, "Invalid worker limit")
    out.mkdir(mode=0o700, exist_ok=True)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Cohort mismatch")
    failed = []
    deadline = time.monotonic() + 96 * 3600
    with (out / "watch.lock").open("a") as lock, ProcessPoolExecutor(max_workers=workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            done = (batch / "feat-lsa/logs/cohort.exit").exists()
            jobs = {}
            for sub in subjects:
                for task in TASKS:
                    dest = out / sub / task
                    if (
                        (dest / "audit.json").exists()
                        or (sub, task) in failed
                        or not ready(batch, sub, task)
                    ):
                        continue
                    dest.parent.mkdir(mode=0o700, exist_ok=True)
                    jobs[pool.submit(publish, dest, analyze, batch, sub, task)] = (sub, task)
            for job, key in jobs.items():
                try:
                    job.result()
                except Exception:
                    traceback.print_exc()
                    failed.append(key)
            if not watch or done or time.monotonic() > deadline:
                break
            time.sleep(60)
    check(not failed, f"Review searchlights: {failed}")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--watch", action="store_true")
    follow(**vars(parser.parse_args()))
