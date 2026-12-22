"""Reconstruct archived ROI noise, with a direct check against FEAT statistics."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import re
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from archive_maps import notebook_masks
from archived_design import MODELS, setting, vest, weights
from feedback import check

MODELS_USED = ("points", "letters_other")


def fit(y, design, con):
    w = weights(design, con)
    x = design - design.mean(axis=0)
    y = y - y.mean(axis=0)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-8)
    error = y - x @ beta
    standardized = w / np.linalg.norm(w, axis=1, keepdims=True)
    return standardized, error, standardized @ y, len(x) - rank


def sample(values, indices, points, shape):
    # Only query the notebook voxels. Padding makes the edge contribution
    # of the spline prefilter negligible; retain original image boundaries.
    start = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - 14)
    stop = np.minimum(shape, np.ceil(points.max(axis=0)).astype(int) + 15)
    volume = np.zeros(stop - start, dtype=np.float32)
    local = tuple((indices - start).T)
    result = np.empty((len(values), len(points)), dtype=np.float32)
    for i, frame in enumerate(values):
        volume[local] = frame
        map_coordinates(volume, (points - start).T, output=result[i], order=3)
    return result


def run_data(project, folder, model, run, xyz, reference, out):
    task, num, suffix = MODELS[model]
    feat = folder / f"L1_task-{task}_model-{num}_run-{run:02}{suffix}.feat"
    fsf = (feat / "design.fsf").read_text()
    for name in ("temphp_yn", "templp_yn", "smooth", "mc", "st", "prewhiten_yn", "ndelete"):
        check(float(setting(fsf, f"fmri({name})")) == 0, "Check historical preprocessing: " + name)
    log = (feat / "logs/feat2_pre").read_text()
    (scale,) = re.findall(
        r"prefiltered_func_data_thresh -mul ([0-9.eE+-]+) prefiltered_func_data_intnorm", log
    )
    rel = Path(setting(fsf, "feat_files(1)").split("/bids/")[-1])
    expected = "affective" if model == "points" else "informative"
    check(
        rel
        == Path(folder.name) / "func" / f"{folder.name}_task-{expected}_run-{run:02}_bold.nii.gz",
        "Unexpected BOLD input",
    )
    bold = nib.load(project / "bids" / rel)

    def grid(name):
        img = nib.load(feat / "stats" / (name + ".nii.gz"))
        check(
            img.shape == bold.shape[:3] and np.allclose(img.affine, bold.affine, atol=1e-4),
            "Grid mismatch",
        )
        return img.get_fdata()

    sigma = np.sqrt(grid("sigmasquareds"))
    points = nib.affines.apply_affine(np.linalg.inv(bold.affine), xyz)
    start = np.floor(points.min(axis=0)).astype(int) - 14
    stop = np.ceil(points.max(axis=0)).astype(int) + 15
    indices = np.argwhere(sigma > 0)
    indices = indices[((indices >= start) & (indices < stop)).all(axis=1)]
    index = tuple(indices.T)
    check(len(indices) > 100 and bold.shape[-1] == 326, "Check time series or coverage")
    # FEAT used a run-wise scalar and --noest. The saved voxel SD fixes
    # the studentization in both observed and simulated coefficient maps.
    y = bold.get_fdata(dtype=np.float32, caching="unchanged")[index].T
    y = y.astype(float) * (float(scale) / sigma[index])
    w, residual, observed, df = fit(y, vest(feat / "design.mat"), vest(feat / "design.con"))
    del y
    sd = np.sqrt(np.sum(residual**2, axis=0) / df)
    sd_error = np.percentile(np.abs(sd - 1), 99.9)
    target = np.array([grid(f"tstat{k}")[index] for k in range(1, 5)])
    t_error = np.percentile(np.abs(observed - target), 99.9)
    check(sd_error < 0.01 and t_error < 0.005, f"FEAT reconstruction: SD {sd_error}, t {t_error}")
    values = sample(np.vstack([observed, residual]), indices, points, sigma.shape)
    t, e = values[:4], values[4:]
    r = min(np.corrcoef(x, z)[0, 1] for x, z in zip(t, reference, strict=True))
    check(r > 0.99, f"Check notebook Z vs reconstructed t: {r}")
    np.testing.assert_allclose(w @ e, 0, atol=1e-4)
    tmp = out / f"{model}_{run}.tmp.npz"
    np.savez(tmp, w=w, t=t, e=e)
    tmp.replace(out / f"{model}_{run}.npz")
    return dict(
        subject=folder.name,
        model=model,
        run=run,
        df=df,
        n=len(indices),
        design_sha256=hashlib.sha256((feat / "design.mat").read_bytes()).hexdigest(),
        t_error_p999=t_error,
        sd_error_p999=sd_error,
        min_corr_z=r,
    )


def reconstruct(project, maps, out, sub, xyz, regions):
    folder = project / "derivatives/fsl" / sub
    dest = out / sub
    dest.mkdir(mode=0o700, exist_ok=True)
    rows = []
    with np.load(maps / f"{sub}.npz") as data:
        for roi, mask in regions.items():
            np.testing.assert_array_equal(data[roi], mask)
        for model in MODELS_USED:
            for run in (1, 2):
                rows.append(run_data(project, folder, model, run, xyz, data[model][run], dest))
                print(sub, model, run, rows[-1]["min_corr_z"], flush=True)
    return rows


def main(project, maps, brain, out, workers):
    from nilearn.maskers import NiftiMasker

    check(1 <= workers <= 4, "Bound simultaneous BOLD reads")
    out.mkdir(mode=0o700, exist_ok=True)
    masker = NiftiMasker(mask_img=str(brain)).fit()
    masks = notebook_masks(project / "masks", masker)
    union = np.logical_or.reduce(list(masks.values()))
    rois = {k: v[union] for k, v in masks.items()}
    grid = masker.mask_img_
    xyz = nib.affines.apply_affine(grid.affine, np.argwhere(grid.get_fdata() > 0)[union])
    labels = sorted(p.stem for p in maps.glob("sub-*.npz"))
    check(len(labels) == 19, "Incomplete cohort")
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(reconstruct, project, maps, out, s, xyz, rois): s
            for s in labels
            if not (out / s / "verified.tsv").exists()
        }
        for job in as_completed(jobs):
            try:
                dest = out / jobs[job]
                frame = pd.DataFrame(job.result())
                frame.to_csv(dest / "verified.tmp", sep="\t", index=False)
                (dest / "verified.tmp").replace(dest / "verified.tsv")
            except Exception:
                print("review", jobs[job], flush=True)
                traceback.print_exc()
    for s in labels:
        rows.append(pd.read_csv(out / s / "verified.tsv", sep="\t"))
    pd.concat(rows).to_csv(out / "audit.tsv", index=False, sep="\t")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "maps", "brain", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    main(**vars(parser.parse_args()))
