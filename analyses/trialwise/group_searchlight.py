"""Align checked within- and cross-task maps for exploratory group searches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from cross_task import DIRECTIONS, INFO, METRICS
from feat_queue import save_table
from feedback import check
from pilot import one
from roi_audit import read_bridge
from searchlight import NAMES, RADIUS_MM
from transfer_qc import screening

SPACE = "MNI152NLin2009cAsym"
CROSS = [
    f"{a}_to_{b}_{target}_{score}" for a, b in DIRECTIONS for target in INFO for score in METRICS
]
WITHIN = {f"within_{name}_r": (task, name) for task, names in NAMES.items() for name in names}
MAPS = [*CROSS, *WITHIN]


def flips(n, limit=8192, seed=81236):
    """Two-sided tests: fix the first sign; sign pattern zero is the observed map."""
    total = 1 << (n - 1)
    rng = np.random.default_rng(seed)
    ids = (
        np.arange(total)
        if total <= limit
        else np.r_[0, rng.choice(total - 1, limit - 1, replace=False) + 1]
    )
    return (1 - 2 * ((ids[:, None] << 1) >> np.arange(n) & 1)).astype(float)


def studentize(z, n):
    # z = signed sum / sqrt(sum of squares). The denominator is flip-invariant.
    return z * np.sqrt((n - 1) / np.maximum(n - z * z, 1e-12))


def sign_search(values, signs, minimum, chunk=2048):
    """Missing observations stay missing; maximize |t| over supported centers."""
    n = np.isfinite(values).sum(axis=0)
    values = np.nan_to_num(values, nan=0.0)
    length = np.linalg.norm(values, axis=0)
    valid = (n >= minimum) & (length > 0)
    check(valid.any() and np.all(signs[0] == 1), "No valid centers or missing identity")
    mean = np.full(n.shape, np.nan)
    mean[valid] = values[:, valid].sum(axis=0) / n[valid]
    t = np.full(n.shape, np.nan)
    maximum = np.zeros(len(signs))
    # Studentization is monotone for fixed n, so maximize before the square root.
    for count in np.unique(n[valid]):
        selected = np.flatnonzero(valid & (n == count))
        extreme = np.zeros(len(signs))
        for start in range(0, len(selected), chunk):
            idx = selected[start : start + chunk]
            norm = values[:, idx] / length[idx]
            for first in range(0, len(signs), 512):
                sl = slice(first, first + 512)
                z = signs[sl] @ norm
                if not first:
                    t[idx] = studentize(z[0], count)
                np.abs(z, out=z)
                extreme[sl] = np.maximum(extreme[sl], z.max(axis=1))
        maximum = np.maximum(maximum, studentize(extreme, count))
    return n, mean, t, maximum


def corrected(t, null):
    abs_t = np.abs(t)
    rank = np.searchsorted(np.sort(null), abs_t - 1e-10, side="left")
    return np.where(np.isfinite(t), (len(null) - rank) / len(null), np.nan)


def paths(batch, sub):
    cross = batch / "cross-task" / sub / "transfer"
    within = batch / "regional/search1" / sub
    return {
        **{k: cross / f"{k}_mean.nii.gz" for k in CROSS},
        **{k: within / task / f"{label}_mean_r.nii.gz" for k, (task, label) in WITHIN.items()},
    }


def template(folder):
    return folder / f"tpl-{SPACE}_res-02_desc-brain_mask.nii.gz"


def sample_ids(source, reference, transform):
    # Resample a 1-based index image once, then pull every measure identically.
    shape = source.GetSize()[::-1]
    ids = sitk.GetImageFromArray(np.arange(1, 1 + math.prod(shape), dtype=np.uint32).reshape(shape))
    ids.CopyInformation(source)
    out = sitk.Resample(ids, reference, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt32)
    return sitk.GetArrayFromImage(out).T.astype(int) - 1


def align(batch, folder, sub, out):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    anat = batch / "jobs" / sub / "derivatives" / sub / "anat"
    # ITK resampling takes a pull transform, output MNI -> input T1w.
    xfm = sitk.ReadTransform(str(one(anat, f"*from-T1w_to-{SPACE}*.h5")))
    ref = sitk.ReadImage(str(template(folder)))
    brain = sitk.GetArrayFromImage(ref).T > 0.5
    native = sitk.ReadImage(str(anat / f"{sub}_desc-brain_mask.nii.gz"))
    moved = sitk.Resample(native, ref, xfm, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    mask = sitk.GetArrayFromImage(moved).T > 0
    dice = 2 * (mask & brain).sum() / (mask.sum() + brain.sum())
    check(dice > 0.90, "Check brain alignment")
    inputs = paths(batch, sub)
    first = next(iter(inputs.values()))
    grid = nib.load(first)
    lookup = sample_ids(sitk.ReadImage(str(first)), ref, xfm)[brain]
    valid = lookup >= 0
    result = np.full((len(MAPS), len(lookup)), np.nan, dtype=np.float32)
    supports = {}
    for i, (name, p) in enumerate(inputs.items()):
        if p.parent not in supports:
            audit = json.loads((p.parent / "audit.json").read_text())
            neighbors = nib.load(p.parent / "neighbors.nii.gz")
            support = neighbors.get_fdata() > 0
            check(
                audit["subject"] == sub
                and audit["radius_mm"] == RADIUS_MM
                and audit["centers"] == support.sum()
                and support.shape == grid.shape
                and np.allclose(neighbors.affine, grid.affine),
                "Invalid searchlight mask",
            )
            supports[p.parent] = support
        obj = nib.load(p)
        x = obj.get_fdata(dtype=np.float32)
        check(
            x.shape == grid.shape
            and np.allclose(obj.affine, grid.affine)
            and np.array_equal(np.isfinite(x), supports[p.parent]),
            "Invalid map grid or support",
        )
        chance = 0.5 if name.endswith("_auc") else 0
        check(np.nanmin(x) >= (0 if chance else -1) and np.nanmax(x) <= 1, "Score out of range")
        result[i, valid] = x.T.ravel()[lookup[valid]] - chance
    check(np.isfinite(result).sum(axis=1).min() > 1000, "Check spatial coverage")
    np.save(out / f"{sub}.npy", result, allow_pickle=False)
    return dict(subject=sub, dice=dice, centers=int(np.isfinite(result[0]).sum()))


def test_one(args):
    root, subs, idx, signs, minimum = args
    x = np.stack([np.load(root / f"{s}.npy", mmap_mode="r")[idx] for s in subs]).astype(float)
    return sign_search(x, signs, minimum)


def save_map(path, data, template_image, brain):
    x = np.full(brain.shape, np.nan, dtype=np.float32)
    x[brain] = data
    nib.save(nib.Nifti1Image(x, template_image.affine), path)


def group(root, subset, ref, roi, output, workers):
    output.mkdir()
    brain = ref.get_fdata() > 0.5
    signs = flips(len(subset))
    minimum = math.ceil(0.8 * len(subset))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats = list(
            pool.map(test_one, [(root, subset, i, signs, minimum) for i in range(len(MAPS))])
        )
    null = np.max([s[3] for s in stats], axis=0)
    np.save(output / "max_abs_t.npy", null, allow_pickle=False)
    rows = []
    for name, (n, mean, t, _) in zip(MAPS, stats, strict=True):
        p = corrected(t, null)
        for key, values in [("n", n), ("effect", mean), ("t", t), ("p_fwe", p)]:
            save_map(output / f"{name}_{key}.nii.gz", values, ref, brain)
        rows.append(
            dict(
                map=name,
                participants=len(subset),
                required=minimum,
                centers=np.isfinite(t).sum(),
                flips=len(null),
                min_p=np.nanmin(p),
                passing=(p <= 0.05).sum(),
                ventral_centers=np.isfinite(t[roi[brain]]).sum(),
                ventral_mean=np.nanmean(mean[roi[brain]]),
            )
        )
    save_table(output / "summary.tsv", pd.DataFrame(rows))
    (output / "subjects.json").write_text(json.dumps(subset, indent=2))
    print(time.ctime(), output.name, len(subset), "participants", len(null), "flips", flush=True)


def run(batch, folder, out, workers, interim):
    check(1 <= workers <= 12, "Worker limit")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Wrong cohort")
    complete = [
        s
        for s in subjects
        if all((p.parent / "audit.json").exists() for p in paths(batch, s).values())
    ]
    check(len(complete) >= 10 and (interim or complete == subjects), "Incomplete cohort")
    ref = nib.load(template(folder))
    check(
        ref.shape == (97, 115, 97) and nib.aff2axcodes(ref.affine) == ("R", "A", "S"),
        "Unexpected template",
    )
    grid = sitk.ReadImage(str(template(folder)))
    bridge = read_bridge(one(batch / "refs", "*xfm.h5"))
    ventral = sitk.ReadImage(str(batch / "refs/limbic_7sub.nii.gz"))
    roi = (
        sitk.GetArrayFromImage(
            sitk.Resample(ventral, grid, bridge, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        ).T
        > 0
    )
    check(roi.any(), "Missing ventral ROI")
    out.mkdir(mode=0o700)
    nib.save(nib.Nifti1Image(roi.astype(np.uint8), ref.affine), out / "ventral.nii.gz")
    aligned = out / "aligned"
    aligned.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(align, batch, folder, s, aligned) for s in complete]
        audit = pd.DataFrame([j.result() for j in jobs])
    save_table(out / "alignment.tsv", audit)
    print(time.ctime(), "aligned", len(audit), "minimum Dice", audit.dice.min(), flush=True)
    group(aligned, complete, ref, roi, out / "available", workers)
    screen = screening(batch, complete)
    lower = screen.loc[screen.lower_motion, "subject"].tolist()
    if len(lower) < len(complete):
        group(aligned, lower, ref, roi, out / "lower_motion", workers)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("folder", type=Path, help="MNI152NLin2009cAsym TemplateFlow directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--interim", action="store_true")
    run(**vars(parser.parse_args()))
