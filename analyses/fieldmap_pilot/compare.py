"""Render local-only, paired GRE unwarp QC from the fMRIPrep 26 work tree."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, gaussian_filter, sobel

from stage import TASKS, check, write_json

ATLAS_HASH = "bbe1327211a4e340fdc4a5652db2818457db31b4d623317f12c7d739a3a07bc2"
REGIONS = {"Hippocampus": (9, 19), "Striatum": (5, 6, 11, 16, 17, 21)}


def one(folder, pattern):
    paths = list(folder.glob(pattern))
    check(len(paths) == 1, f"Expected one {pattern} in {folder}")
    return paths[0]


def voxels(path, ref):
    image = nib.load(path)
    check(
        image.shape[:3] == ref.shape and np.allclose(image.affine, ref.affine, atol=1e-4),
        "Reference grid mismatch",
    )
    data = image.get_fdata().squeeze()
    check(data.shape == ref.shape and np.isfinite(data).all(), "Invalid volume")
    return data


def roi_maps(atlas_to_t1, atlas, t1, func, stem, ref_path):
    # ITK resampling needs the pullback (run -> anatomy -> atlas).
    run_to_t1 = sitk.ReadTransform(str(one(func, stem + "_from-run_to-T1w*.txt"))).GetInverse()
    transform = sitk.CompositeTransform([atlas_to_t1, run_to_t1])
    ref = sitk.ReadImage(str(ref_path))
    labels = sitk.Resample(atlas, ref, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    aligned = sitk.Resample(t1, ref, run_to_t1, sitk.sitkLinear, 0, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(labels).T, sitk.GetArrayFromImage(aligned).T


def to_anatomy(image, t1, xfm):
    result = sitk.Resample(image, t1, xfm, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    return sitk.GetArrayFromImage(result)


def coverage(deriv, subject, atlas, t1, atlas_to_t1):
    # Count voxels on the full anatomical grid, including those below the slab.
    full_labels = to_anatomy(atlas, t1, atlas_to_t1)
    result = {}
    regions = {
        **REGIONS,
        "Left hippocampus": (9,),
        "Right hippocampus": (19,),
        "Accumbens": (11, 21),
        "Caudate": (5, 16),
        "Putamen": (6, 17),
    }
    masks = {name: np.isin(full_labels, ids) for name, ids in regions.items()}
    func = deriv / subject / "func"
    common = np.ones_like(full_labels, dtype=bool)
    for task in TASKS:
        for run in ("01", "02"):
            key = f"task-{task}_run-{run}"
            stem = subject + "_" + key
            xfm = sitk.ReadTransform(str(one(func, stem + "_from-run_to-T1w*.txt")))
            mask = sitk.ReadImage(str(func / (stem + "_space-run_desc-brain_mask.nii.gz")))
            slab = sitk.Image(mask.GetSize(), sitk.sitkUInt8) + 1
            slab.CopyInformation(mask)
            inside = to_anatomy(slab, t1, xfm) > 0
            usable = to_anatomy(mask, t1, xfm) > 0
            check(not (usable & ~inside).any(), "Mask outside acquired slab")
            common &= usable
            result[key] = {
                name: {"in_slab": float(inside[m].mean()), "in_brain_mask": float(usable[m].mean())}
                for name, m in masks.items()
            }
    result["common_brain_mask"] = {name: float(common[m].mean()) for name, m in masks.items()}
    return result


def edge_agreement(a, b, mask):
    # Descriptive only: absolute alignment of gradient directions weighted by strength.
    def gradient(data):
        smooth = gaussian_filter(data, 0.8)
        return np.stack([sobel(smooth, axis=k)[mask] for k in range(3)])

    x, y = gradient(a), gradient(b)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    check(denom > 0, "Empty edge comparison")
    return float(np.abs(np.sum(x * y, axis=0)).sum() / denom)


def panel(axes, title, roi, chosen, anat, before, after, limits):
    counts = chosen.sum(axis=(0, 1))
    check(counts.max() > 0, "Missing target on this slab")
    z = int(np.argmax(counts))
    x, y = np.where(roi[:, :, z])
    cx, cy = (int((a.max() + a.min()) / 2) for a in (x, y))
    w = max(26, (x.max() - x.min()) // 2 + 7, y.max() - y.min() + 6)
    h = int(np.ceil(w * 0.54))
    crop = (slice(cx - w, cx + w + 1), slice(cy - h, cy + h + 1), z)
    check(
        cx >= w and cy >= h and cx + w < roi.shape[0] and cy + h < roi.shape[1],
        "Crop outside field of view",
    )
    # LAS acquisition: flip x so the participant's left is page left.
    for i, (ax, image) in enumerate(zip(axes, (anat, before, after), strict=True)):
        lo, hi = (0, np.percentile(anat[anat > 0], 99.6)) if i == 0 else limits
        ax.imshow(
            image[crop][::-1].T,
            cmap="gray",
            vmin=lo,
            vmax=hi,
            origin="lower",
            interpolation="bilinear",
        )
        ax.contour(
            roi[crop][::-1].T.astype(float), levels=[0.5], colors=["#55E2DC"], linewidths=0.85
        )
        ax.set_axis_off()
        if i == 0:
            ax.text(
                0,
                1.03,
                f"{title}   /   slice {z + 1}",
                transform=ax.transAxes,
                color="white",
                fontsize=11,
                weight="bold",
            )
    return z + 1


def compare(deriv, wf, subject, atlas, key, dest, t1_image, atlas_to_t1):
    stem = subject + "_" + key
    func = deriv / subject / "func"
    fit = wf / ("bold_fit_" + key.replace("-", "_") + "_wf")
    reports = wf / ("func_fit_reports_" + key.replace("-", "_") + "_wf")
    ref_path = func / (stem + "_space-run_boldref.nii.gz")
    ref = nib.load(ref_path)
    check(nib.aff2axcodes(ref.affine) == ("L", "A", "S"), "Review display orientation")
    before_f = one(fit / "enhance_and_skullstrip_bold_wf/n4_correct", "*.nii.gz")
    after_f = one(fit / "unwarp_boldref", "*.nii.gz")
    hz_f = one(fit / "boldref_fmap", "*fieldmaprec.nii.gz")
    record = (fit / "unwarp_boldref/_report/report.rst").read_text().splitlines()
    for label, path in (("in_file", before_f), ("out_file", after_f), ("fieldmap", hz_f)):
        check(
            any(
                s.startswith("* " + label + " : /work/")
                and s.endswith("/" + path.relative_to(wf).as_posix())
                for s in record
            ),
            "Files do not match unwarp provenance",
        )
    check("* pe_dir : j-" in record and "* ro_time : 0.0438149" in record, "Unexpected readout")
    before, after, hz = [voxels(f, ref) for f in (before_f, after_f, hz_f)]
    t1 = voxels(one(reports / "t1w_boldref", "*.nii.gz"), ref)
    mask = voxels(func / (stem + "_space-run_desc-brain_mask.nii.gz"), ref) > 0
    labels, aligned = roi_maps(atlas_to_t1, atlas, t1_image, func, stem, ref_path)
    check(np.corrcoef(t1.ravel(), aligned.ravel())[0, 1] > 0.98, "Check transform direction")
    shift = np.abs(hz) * 0.0438149 * ref.header.get_zooms()[1]
    limits = np.percentile(np.r_[before[mask], after[mask]], [1, 99.8])
    results = {}
    fig, axes = plt.subplots(4, 3, figsize=(14.5, 12), facecolor="#101518")
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.06, top=0.88, wspace=0.035, hspace=0.20)
    fig.text(
        0.025,
        0.96,
        key.replace("task-", "").replace("_run-", "  /  run ").title()
        + "    |    GRE distortion correction",
        fontsize=19,
        weight="bold",
        color="white",
    )
    for i, name in enumerate(("T1w reference", "Before unwarping", "After unwarping")):
        fig.text(0.025 + i * 0.32, 0.917, name, color="#B2CCC9", fontsize=14, weight="bold")
    for i, (name, ids) in enumerate(REGIONS.items()):
        roi = np.isin(labels, ids)
        local = binary_dilation(roi, iterations=2) & mask
        valid = roi & mask
        check(valid.any(), "No covered atlas voxels")
        # Two representative levels, selected by atlas area, never by improvement.
        if name == "Hippocampus":
            middle = np.median(np.where(roi)[2])
            upper = np.arange(ref.shape[2])[None, None, :] > middle
            targets = [("Hippocampus: lower", roi & ~upper), ("Hippocampus: upper", roi & upper)]
        else:
            targets = [
                ("Striatum: accumbens level", np.isin(labels, [11, 21])),
                ("Striatum: caudate level", np.isin(labels, [5, 16])),
            ]
        slices = [
            panel(axes[2 * i + j], title, roi, selected, t1, before, after, limits)
            for j, (title, selected) in enumerate(targets)
        ]
        results[name] = {
            "slices_one_based": slices,
            "shift_mm_p50_p95": np.percentile(shift[valid], [50, 95]).tolist(),
            "edge_before": edge_agreement(t1, before, local),
            "edge_after": edge_agreement(t1, after, local),
            "in_slab_atlas_voxels": int(roi.sum()),
            "in_brain_voxels": int(valid.sum()),
        }
    fig.text(
        0.025,
        0.021,
        "Left on page = participant left    /    Anterior up    /    "
        "Teal: Harvard-Oxford atlas guide    /    Matched BOLD intensity scale",
        fontsize=11,
        color="#B2CCC9",
    )
    fig.savefig(dest / (key + ".png"), dpi=130)
    plt.close(fig)
    return results


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("derivatives", "work", "atlas", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("subject")
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    check(sha256(args.atlas.read_bytes()).hexdigest() == ATLAS_HASH, "Wrong HOSPA atlas")
    atlas = sitk.ReadImage(str(args.atlas))
    flow = one(args.work, "fmriprep_26_0_wf/" + args.subject.replace("-", "_") + "_wf")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    anat = args.derivatives / args.subject / "anat"
    t1 = sitk.ReadImage(str(anat / (args.subject + "_desc-preproc_T1w.nii.gz")))
    xfm = sitk.ReadTransform(str(one(anat, "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    fractions = coverage(args.derivatives, args.subject, atlas, t1, xfm)
    write_json(args.output / "coverage.json", fractions)
    if args.coverage_only:
        print(json.dumps(fractions))
        raise SystemExit(0)
    results = {}
    for task in TASKS:
        for run in ("01", "02"):
            key = f"task-{task}_run-{run}"
            results[key] = compare(
                args.derivatives, flow, args.subject, atlas, key, args.output, t1, xfm
            )
    write_json(args.output / "summary.json", results)
    print(json.dumps(results))
