"""Compare scanner slab geometry, fitted pose and direct EPI alignment across tasks."""

import argparse
import json
import os
from pathlib import Path
import re

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from compare import one, voxels
from roi_audit import load_rois, map_rois, read_bridge
from slab_support import fit_epi, hmc, support
from stage import check


def prescription(reference, volume):
    def geometry(obj):
        center = nib.affines.apply_affine(obj.affine, (np.array(obj.shape[:3]) - 1) / 2)
        normal = obj.affine[:3, 2]
        return center, normal / np.linalg.norm(normal)

    a, u = geometry(reference)
    b, v = geometry(volume)
    return float((b - a) @ u), float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))


def static(points, volume):
    z, valid = support(points, volume, np.eye(3)[None], np.zeros((1, 3)))
    distance = (z[0] + 0.5) * np.linalg.norm(volume.affine[:3, 2])
    return distance, valid[0]


def load_runs(main, guess, converted, sub):
    check(re.fullmatch(r"sub-[a-zA-Z0-9]+", sub), "Invalid participant label")
    folder = converted / sub
    entries = json.loads((folder / "manifest.json").read_text())
    runs = []
    for row in sorted(entries, key=lambda x: x["series"]):
        if row["role"] != "func":
            continue
        stem = row["stem"].removesuffix("_bold")
        task = stem.split("_task-")[1].split("_")[0]
        run = int(stem.split("_run-")[1])
        job = (guess if task == "card" else main) / "jobs" / sub
        func = job / "derivatives" / sub / "func"
        raw = job / "pilot/input" / sub / "func" / (stem + "_bold.nii.gz")
        vol = nib.load(raw)
        source = nib.load(folder / row["image"])
        check(
            vol.shape == source.shape
            and vol.shape[2] == 30
            and np.allclose(vol.affine, source.affine, atol=0.001)
            and np.allclose(vol.affine, vol.get_qform(), atol=0.001),
            "Check scan geometry",
        )
        meta = json.loads(raw.with_suffix("").with_suffix(".json").read_text())
        check(meta["PhaseEncodingDirection"] == "j-", "Check slice direction")
        path = func / (stem + "_space-run_boldref.nii.gz")
        check(np.allclose(nib.load(path).affine, vol.affine), "Run grid mismatch")
        runs.append(
            dict(
                series=row["series"],
                label=f"{task.title() if task != 'card' else 'Guessing'} {run}",
                task=task,
                stem=stem,
                func=func,
                volume=vol,
                bold=sitk.ReadImage(str(path), sitk.sitkFloat32),
                transform=sitk.ReadTransform(
                    str(one(func, stem + "_from-run_to-T1w*.txt"))
                ),
            )
        )
    check(
        len(runs) == 6
        and [r["task"] for r in runs[4:]] == ["card", "card"]
        and sorted(r["task"] for r in runs[:4])
        == ["affective"] * 2 + ["informative"] * 2,
        "Check scan order",
    )
    return runs


def compare_paths(a, b, brain, paths):
    """Score competing pullbacks on the same interior EPI voxels."""
    fixed = a["bold"]
    mask = b["func"] / (b["stem"] + "_space-run_desc-brain_mask.nii.gz")
    moving_mask = sitk.ReadImage(str(mask), sitk.sitkUInt8)
    inside = sitk.GetArrayFromImage(sitk.BinaryErode(brain, [2] * 3)) > 0
    core = sitk.BinaryErode(moving_mask, [2] * 3)
    data = {}
    for key, xfm in paths.items():
        proj = sitk.Resample(
            core, fixed, xfm, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
        )
        inside &= sitk.GetArrayFromImage(proj) > 0
        epi = sitk.Resample(b["bold"], fixed, xfm, sitk.sitkLinear, 0, sitk.sitkFloat32)
        data[key] = sitk.GetArrayFromImage(epi)
    check(inside.sum() > 10000, "Insufficient EPI overlap")
    x = sitk.GetArrayFromImage(fixed)[inside]
    result = {}
    for key, xfm in paths.items():
        pts = np.array([xfm.TransformPoint(p) for p in a["points"]])
        _, valid = static(pts, b["volume"])
        result[key + "_fraction"] = valid.mean()
        result[key + "_distance_mm"] = np.median(
            np.linalg.norm(pts - b["points"], axis=1)
        )
        result[key + "_r"] = np.corrcoef(x, data[key][inside])[0, 1]
    return result


def anatomical_reference(main, runs):
    first = runs[0]
    anat = first["func"].parent / "anat"
    refs = main / "refs"
    path = first["func"] / (first["stem"] + "_space-T1w_desc-brain_mask.nii.gz")
    ref = sitk.ReadImage(str(path))
    grid = nib.load(path)
    mni = sitk.ReadTransform(str(one(anat, "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    roi = map_rois(
        load_rois(refs, one(refs, "*HOSPA*.nii.gz")),
        ref,
        [mni],
        read_bridge(one(refs, "*xfm.h5")),
    )["anterior"]
    return anat, ref, grid, roi


def inspect(main, guess, converted, sub, out):
    out.mkdir(mode=0o700)
    runs = load_runs(main, guess, converted, sub)
    _, _, grid, roi = anatomical_reference(main, runs)
    lps = nib.affines.apply_affine(grid.affine, np.argwhere(roi)) * [-1, -1, 1]
    for r in runs:
        r["points"] = np.array([r["transform"].TransformPoint(pt) for pt in lps])
    rows = []
    for r in runs:
        vol, func, stem = r["volume"], r["func"], r["stem"]
        pts = r["points"]
        offset, angle = prescription(runs[0]["volume"], vol)
        distance, valid = static(pts, vol)
        # Counterfactuals are geometric; no missing signal is reconstructed.
        last_pose, at_last = static(runs[3]["points"], vol)
        last_base, _ = static(runs[3]["points"], runs[3]["volume"])
        _, at_main = static(pts, runs[3]["volume"])
        mask = (
            voxels(func / (stem + "_space-T1w_desc-brain_mask.nii.gz"), grid)[roi] > 0
        )
        _, dynamic = support(
            pts, vol, *hmc(one(func, stem + "_from-orig_to-run*txt"), vol.shape[3])
        )
        rows.append(
            dict(
                series=r["series"],
                scan=r["label"],
                offset_mm=offset,
                angle_deg=angle,
                total=len(pts),
                in_volume=valid.sum(),
                retained=mask.sum(),
                mask_disagreement=(valid != mask).sum(),
                median_clearance_mm=np.median(distance),
                prescription_loss_mm=np.median(last_base - last_pose),
                pose_loss_mm=np.median(last_pose - distance),
                last_main_pose_fraction=at_last.mean(),
                last_main_grid_fraction=at_main.mean(),
                frame_median=np.median(dynamic.mean(axis=1)),
                frame_p95=np.percentile(dynamic.mean(axis=1), 95),
            )
        )
    pd.DataFrame(rows).to_csv(out / "geometry.tsv", sep="\t", index=False)
    checks = []
    fitted = {}
    for i, j in [(4, 5), (0, 3), (0, 4), (0, 5), (2, 4), (2, 5), (3, 4), (3, 5)]:
        a, b = runs[i], runs[j]
        brain = sitk.ReadImage(
            str(a["func"] / (a["stem"] + "_space-run_desc-brain_mask.nii.gz")),
            sitk.sitkUInt8,
        )
        fitted[i, j] = fit_epi(a["bold"], b["bold"], brain)
        paths = dict(
            via_t1=sitk.CompositeTransform(
                [b["transform"], a["transform"].GetInverse()]
            ),
            direct=fitted[i, j],
        )
        if j == 5 and i < 4:
            paths["via_guess1"] = sitk.CompositeTransform([fitted[4, 5], fitted[i, 4]])
        result = compare_paths(a, b, brain, paths)
        check(
            np.isclose(result["via_t1_fraction"], rows[j]["in_volume"] / len(lps)),
            "Transform mismatch",
        )
        checks.append(dict(anchor=a["label"], target=b["label"], **result))
    pd.DataFrame(checks).to_csv(out / "alignment.tsv", sep="\t", index=False)


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("main", "guess", "converted", "sub", "out"):
        cli.add_argument(key, type=str if key == "sub" else Path)
    inspect(**vars(cli.parse_args()))
