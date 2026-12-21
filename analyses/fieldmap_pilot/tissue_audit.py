"""Classify functional mask changes using registered T1w tissue labels."""

import argparse
import os
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from compare import one, to_anatomy, voxels
from roi_audit import probe
from stage import TASKS, check, write_json

LABELS = {"GM": 1, "WM": 2, "CSF": 3}


def load_anatomy(participant):
    prefix = participant / "anat" / participant.name
    brain = sitk.ReadImage(f"{prefix}_desc-brain_mask.nii.gz")
    path = f"{prefix}_dseg.nii.gz"
    labels = sitk.ReadImage(path)
    check(brain.IsSameImageGeometryAs(labels), "Anatomical grid mismatch")
    data = sitk.GetArrayViewFromImage(labels)
    check(np.isin(data, [0, *LABELS.values()]).all(), "Unknown anatomical labels")
    probabilities = {}
    for name, label in LABELS.items():
        prob = sitk.ReadImage(f"{prefix}_label-{name}_probseg.nii.gz")
        check(brain.IsSameImageGeometryAs(prob), "Tissue grid mismatch")
        values = sitk.GetArrayViewFromImage(prob)
        confident = values > 0.9
        check(
            values.min() >= 0
            and values.max() <= 1.00001
            and confident.any()
            and (data[confident] == label).all(),
            f"Verify tissue probabilities and label for {name}",
        )
        probabilities[name] = prob
    return brain, labels, probabilities


def counts(selection, inside, labels, tissue_probability):
    within = selection & inside
    result = {k: int((within & (labels == v)).sum()) for k, v in LABELS.items()}
    result["outside"] = int((selection & ~inside).sum())
    result["unclassified"] = int((within & (labels == 0)).sum())
    check(sum(result.values()) == selection.sum(), "Incomplete tissue partition")
    result["total"] = int(selection.sum())
    result["GM_WM"] = result["GM"] + result["WM"]
    result["weighted_GM_WM"] = float(tissue_probability[within].sum(dtype=np.float64))
    return result


def changes(baseline, padded):
    return {
        "added": padded & ~baseline,
        "removed": baseline & ~padded,
        "retained": baseline & padded,
    }


def audit(participant, probes):
    brain, labels, probabilities = load_anatomy(participant)
    func = participant / "func"
    runs = {}
    pooled = {}
    for task in TASKS:
        for run in ("01", "02"):
            key = f"task-{task}_run-{run}"
            stem = participant.name + "_" + key
            path = func / (stem + "_space-run_boldref.nii.gz")
            ref = nib.load(path)
            target = sitk.ReadImage(str(path))
            xfm = sitk.ReadTransform(str(one(func, stem + "_from-run_to-T1w*.txt"))).GetInverse()
            inside = to_anatomy(brain, target, xfm).T > 0
            seg = to_anatomy(labels, target, xfm).T
            # Use continuous probabilities as a sensitivity check at tissue boundaries.
            tissue = np.zeros(ref.shape, dtype=np.float32)
            for name in ("GM", "WM"):
                resampled = sitk.Resample(
                    probabilities[name], target, xfm, sitk.sitkLinear, 0, sitk.sitkFloat32
                )
                tissue += sitk.GetArrayViewFromImage(resampled).T
            check(tissue.max() <= 1.0001, "Invalid tissue sum")
            baseline = voxels(func / (stem + "_space-run_desc-brain_mask.nii.gz"), ref) > 0
            folder = probes / key
            _, tested = probe(folder, None, baseline, {}, inside, ref)
            masks = changes(baseline, tested["padded"])
            runs[key] = {}
            for name, mask in masks.items():
                stats = counts(mask, inside, seg, tissue)
                pooled.setdefault(name, Counter()).update(stats)
                runs[key][name] = stats
    return {"runs": runs, "pooled_run_voxels": pooled}


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("participant", "probes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    check(not args.output.exists(), "Choose a new output path")
    result = audit(args.participant, args.probes)
    write_json(args.output, result)
    print(result["pooled_run_voxels"])
