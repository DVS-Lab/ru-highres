"""Inspect anterior hippocampal slab support in the exported functional T1w grid."""

import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from compare import one, voxels
from roi_audit import load_rois, map_rois, read_bridge
from stage import check, write_json


def hmc(path, count):
    lines = path.read_text().splitlines()
    params = [
        list(map(float, line.split()[1:])) for line in lines if line.startswith("Parameters:")
    ]
    fixed = [
        list(map(float, line.split()[1:])) for line in lines if line.startswith("FixedParameters:")
    ]
    check(
        len(params) == len(fixed) == count
        and np.shape(params) == (count, 12)
        and np.shape(fixed) == (count, 3)
        and not np.any(fixed),
        "Unexpected ITK motion format",
    )
    values = np.asarray(params)
    check(np.isfinite(values).all(), "Invalid motion parameters")
    return values[:, :9].reshape(-1, 3, 3), values[:, 9:]


def support(points, volume, rotations, offsets):
    # Output T1w positions have already been pulled back to the run in LPS mm.
    # Apply the volume pullback, then convert LPS to input voxel coordinates.
    affine = np.linalg.inv(volume.affine) @ np.diag([-1.0, -1.0, 1.0, 1.0])
    source = points @ rotations.transpose(0, 2, 1) + offsets[:, None, :]
    xyz = source @ affine[:3, :3].T + affine[:3, 3]
    check(
        np.all(xyz[:, :, :2] >= -0.5) and np.all(xyz[:, :, :2] < np.array(volume.shape[:2]) - 0.5),
        "Review through-plane assumption: near an in-plane edge",
    )
    z = xyz[:, :, 2]
    return z, (z >= -0.5) & (z < volume.shape[2] - 0.5)


def fit_epi(fixed, moving, brain):
    method = sitk.ImageRegistrationMethod()
    init = sitk.Euler3DTransform()
    init.SetCenter(
        fixed.TransformContinuousIndexToPhysicalPoint((np.array(fixed.GetSize()) - 1) / 2)
    )
    method.SetMetricAsCorrelation()
    method.SetMetricFixedMask(brain)
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(0.22, 42)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetShrinkFactorsPerLevel([3, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0.5])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2, minStep=0.005, numberOfIterations=150, relaxationFactor=0.6
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(init, inPlace=False)
    return method.Execute(fixed, moving)


def compare_registration(fixed, moving, brain, points, target, volume):
    fitted = fit_epi(fixed, moving, brain)
    direct = np.array([fitted.TransformPoint(pt) for pt in points])
    _, valid = support(direct, volume, np.eye(3)[None], np.zeros((1, 3)))
    return dict(
        last_scan_coverage=float(valid.mean()),
        median_difference_mm=float(np.median(np.linalg.norm(target - direct, axis=1))),
    )


def inspect(batch, subject, out):
    job = batch / "jobs" / subject
    participant = job / "derivatives" / subject
    func = participant / "func"
    refs = batch / "refs"
    order = json.loads((batch / "first-level/order.json").read_text())[subject]
    check(sorted(order.values()) == [1, 2], "Check counterbalancing")
    stems = {
        order[task] + 2 * (r - 1): f"{subject}_task-{task}_run-{r:02}"
        for task in order
        for r in [1, 2]
    }
    files = [func / (stems[i] + "_space-T1w_desc-brain_mask.nii.gz") for i in range(1, 5)]
    grid = nib.load(files[0])
    reference = sitk.ReadImage(str(files[0]))
    transform = sitk.ReadTransform(
        str(one(participant / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5"))
    )
    roi = map_rois(
        load_rois(refs, one(refs, "*HOSPA*.nii.gz")),
        reference,
        [transform],
        read_bridge(one(refs, "*xfm.h5")),
    )["anterior"]
    masks = np.stack([voxels(f, grid) > 0 for f in files])
    common = masks.all(axis=0)
    ras = nib.affines.apply_affine(grid.affine, np.argwhere(roi))
    points = []
    coverage = []
    boldrefs = []
    fd = []
    stats = []
    out.mkdir(mode=0o700)
    for scan in range(1, 5):
        stem = stems[scan]
        coreg = sitk.ReadTransform(str(one(func, stem + "_from-run_to-T1w*.txt")))
        raw = job / "pilot/input" / subject / "func" / (stem + "_bold.nii.gz")
        check(
            json.loads(raw.with_suffix("").with_suffix(".json").read_text())[
                "PhaseEncodingDirection"
            ]
            == "j-",
            "Field may change slice coordinate",
        )
        volume = nib.load(raw)
        check(volume.shape[2:] == (30, 326), "Unexpected acquisition")
        runref = func / (stem + "_space-run_boldref.nii.gz")
        check(np.allclose(nib.load(runref).affine, volume.affine), "Run grid mismatch")
        boldrefs.append(sitk.ReadImage(str(runref), sitk.sitkFloat32))
        pts = np.array([coreg.TransformPoint(q) for q in ras * [-1, -1, 1]])
        points.append(pts)
        z, slab = support(pts, volume, np.eye(3)[None], np.zeros((1, 3)))
        mask = masks[scan - 1][roi]
        _, dynamic = support(pts, volume, *hmc(one(func, stem + "_from-orig_to-run*txt"), 326))
        coverage.append(dynamic)
        motion = pd.read_csv(
            func / (stem + "_desc-confounds_timeseries.tsv"), sep="\t"
        ).framewise_displacement
        fd.append(motion.fillna(0).to_numpy())
        image = nib.load(func / (stem + "_space-T1w_desc-preproc_bold.nii.gz"))
        check(
            np.allclose(image.affine, grid.affine) and image.shape == (*grid.shape, 326),
            "BOLD mismatch",
        )
        data = image.get_fdata(dtype=np.float32, caching="unchanged")[roi].T
        check(np.isfinite(data).all(), "Invalid signal")
        in_common = common[roi]
        row = dict(
            scan=scan,
            task=stem.split("task-")[1].split("_")[0],
            run=int(stem[-1]),
            total=len(pts),
            kept=int(mask.sum()),
            below=int((z < -0.5).sum()),
            above=int((z >= 29.5).sum()),
            lost_inside=int((slab[0] & ~mask).sum()),
            median_slice=float(np.median(z)),
            mean_fd=float(motion.mean()),
            over_half=int((motion > 0.5).sum()),
            supported_fraction_p05_p50_p95=np.percentile(
                dynamic.mean(axis=1), [5, 50, 95]
            ).tolist(),
            common_always=int(dynamic[:, in_common].all(axis=0).sum()),
            common_95pct=int((dynamic[:, in_common].mean(axis=0) >= 0.95).sum()),
        )
        for label, subset in [("supported", dynamic), ("outside", ~dynamic)]:
            if subset.any():
                row[label + "_signal_p50"] = float(np.median(data[subset]))
        stats.append(row)
        print(row, flush=True)
    for i in range(3):
        brain = sitk.ReadImage(
            str(func / (stems[i + 1] + "_space-run_desc-brain_mask.nii.gz")), sitk.sitkUInt8
        )
        stats[i]["epi_check"] = compare_registration(
            boldrefs[i], boldrefs[-1], brain, points[i], points[-1], volume
        )
    coverage = np.stack(coverage)
    result = dict(
        runs=stats,
        common=int(common[roi].sum()),
        common_always=int((common[roi] & coverage.all(axis=(0, 1))).sum()),
        common_95pct_per_run=int((common[roi] & (coverage.mean(axis=1) >= 0.95).all(axis=0)).sum()),
    )
    write_json(out / "support.json", result)
    pd.DataFrame(
        dict(
            scan=np.repeat(np.arange(1, 5), 326),
            volume=np.tile(np.arange(326), 4),
            fraction=coverage.mean(axis=2).ravel(),
            fd=np.ravel(fd),
        )
    ).to_csv(out / "support.tsv", sep="\t", index=False)
    plot(out, participant, reference, roi, masks, stats, coverage, fd)


def plot(out, participant, ref, roi, masks, stats, coverage, fd):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    anatomy = sitk.ReadImage(str(one(participant / "anat", "*_desc-preproc_T1w.nii.gz")))
    brain = sitk.ReadImage(str(one(participant / "anat", "*_desc-brain_mask.nii.gz")))
    t1 = sitk.GetArrayFromImage(
        sitk.Resample(anatomy, ref, sitk.Transform(), sitk.sitkLinear, 0, sitk.sitkFloat32)
    ).T
    keep = sitk.GetArrayFromImage(
        sitk.Resample(brain, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    ).T
    t1[keep == 0] = 0
    y = int(np.argmax(roi.sum(axis=(0, 2))))
    xyz = np.argwhere(roi)
    x0, x1 = xyz[:, 0].min() - 7, xyz[:, 0].max() + 7
    z0, z1 = xyz[:, 2].min() - 8, xyz[:, 2].max() + 10
    ink = "#142e3f"
    teal = "#29cfbd"
    red = "#ff7752"
    fig, axes = plt.subplots(3, 4, figsize=(14, 7.6), gridspec_kw={"height_ratios": [1.45, 1, 1]})
    fig.subplots_adjust(top=0.78, bottom=0.145, left=0.085, right=0.98, hspace=0.44, wspace=0.105)
    fig.text(
        0.085,
        0.925,
        participant.name + "   /   Anterior hippocampal coverage",
        size=20,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.085,
        0.87,
        "Teal: retained ROI      Orange: missing ROI      White line: exported mask boundary      Left on image = participant left",
        size=11,
        color=ink,
    )
    for i, (mask, r) in enumerate(zip(masks, stats, strict=True)):
        ax = axes[0, i]
        ax.imshow(
            t1[:, y, :].T,
            origin="lower",
            cmap="gray",
            vmin=0,
            vmax=np.percentile(t1[keep > 0], 99.8),
        )
        ax.contour(mask[:, y, :].T, levels=[0.5], colors="white", linewidths=1)
        layer = np.zeros((*roi[:, y, :].T.shape, 4))
        for sel, color in [(roi & mask, teal), (roi & ~mask, red)]:
            layer[sel[:, y, :].T] = to_rgba(color, 0.9)
        ax.imshow(layer, origin="lower", interpolation="nearest")
        ax.set(xlim=(x0, x1), ylim=(z0, z1))
        ax.set_axis_off()
        ax.set_title(
            f"{i + 1}   {r['task'].title()} {r['run']}   |   {100 * r['kept'] / r['total']:.1f}%",
            fontsize=11,
            color=ink,
            weight="bold",
        )
        a, b = axes[1:, i]
        a.plot(coverage[i].mean(axis=1) * 100, color="#006f71", linewidth=1.2)
        a.axhline(100 * r["kept"] / r["total"], ls="--", color=ink, lw=0.8)
        a.set_ylim(0, 105)
        b.plot(fd[i], color="#ad4226", linewidth=1)
        b.set_ylim(0, max(1.5, np.max(fd) * 1.05))
        b.axhline(0.5, ls="--", color=ink, lw=0.8)
        for row in (a, b):
            row.set(xlim=(0, 325), xticks=[0, 100, 200, 300])
            row.grid(axis="y", alpha=0.15)
            row.spines[["top", "right"]].set_visible(False)
            row.tick_params(labelleft=i == 0, labelbottom=row == b, labelsize=9)
    axes[1, 0].set_ylabel("In slab (%)")
    axes[2, 0].set_ylabel("FD (mm)")
    fig.text(
        0.085,
        0.064,
        "Volume (0-325) within scan. Dashed lines: static ROI coverage (middle) and 0.5 mm FD (bottom).",
        fontsize=10,
        color=ink,
    )
    fig.text(
        0.085,
        0.029,
        "Coverage traces use rigid transforms and the slice boundary, not an intensity cutoff. Titles use the entire bilateral ROI.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(out / "support.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("subject")
    parser.add_argument("out", type=Path)
    inspect(**vars(parser.parse_args()))
