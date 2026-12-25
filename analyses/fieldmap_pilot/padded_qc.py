"""Verify in-workflow padding and measure four-run coverage on exported T1w grids."""

import argparse
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from compare import one, voxels
from roi_audit import audit, load_rois, map_rois, read_bridge
from stage import TASKS, check, write_json


def check_crop(ref, extended, strip, first):
    check(extended.shape == (*ref.shape[:2], 56) and strip.shape == extended.shape, "Wrong padding")
    check(ref.shape == first.shape and ref.shape[2] == 30, "Wrong crop")
    check(np.array_equal(extended[:, :, 13:43], ref), "Central slices changed")
    check(
        (extended[:, :, :13] == ref[:, :, :1]).all()
        and (extended[:, :, 43:] == ref[:, :, -1:]).all(),
        "Wrong end slices",
    )
    check(np.array_equal(first, strip[:, :, 13:43]) and first.any(), "Wrong BET mask crop")


def verify_padding(job, *, tasks=TASKS, runs=("01", "02")):
    check(
        runs == ("01", "02") or (tasks == ("card",) and runs in (("01",), ("02",))),
        "Invalid run selection",
    )
    subject = job.name
    work = job / "work"
    flow = work / "fmriprep_26_0_wf" / (subject.replace("-", "_") + "_wf")
    expected = set()
    for task in tasks:
        for run in runs:
            key = f"task-{task}_run-{run}"
            stem = f"{subject}_{key}_space-run_boldref"
            expected.add(stem)
            record = work / "padding-audit" / stem
            fit = flow / ("bold_fit_" + key.replace("-", "_") + "_wf")
            ref = nib.load(one(fit / "unwarp_boldref", "*.nii.gz"))
            first = fit / "skullstrip_bold_wf/skullstrip_first_pass"
            mask = voxels(one(first, "*brain_mask.nii.gz"), ref)
            ext = nib.load(record / "extended.nii.gz")
            strip = voxels(record / "strip_mask.nii.gz", ext)
            check_crop(ref.get_fdata(), ext.get_fdata(), strip, mask)
    check({f.name for f in (work / "padding-audit").iterdir()} == expected, "Unexpected BET calls")


def evaluate(job, refs):
    verify_padding(job)
    participant = job / "derivatives" / job.name
    atlas = one(refs, "*HOSPA*.nii.gz")
    bridge = one(refs, "*xfm.h5")
    result = audit(
        argparse.Namespace(
            participant=participant,
            work=job / "work",
            masks=refs,
            atlas=atlas,
            bridge=bridge,
            probes=None,
            signal=True,
        )
    )
    files = sorted((participant / "func").glob("*_space-T1w_desc-brain_mask.nii.gz"))
    check(len(files) == 4, "Missing T1w masks")
    reference = nib.load(files[0])
    common = np.logical_and.reduce([voxels(f, reference) > 0 for f in files])
    transform = sitk.ReadTransform(
        str(one(participant / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5"))
    )
    rois = map_rois(
        load_rois(refs, atlas), sitk.ReadImage(str(files[0])), [transform], read_bridge(bridge)
    )
    check(all(mask.any() for mask in rois.values()), "Empty ROI")
    result["common_t1w"] = {name: float(common[mask].mean()) for name, mask in rois.items()}
    result["review"] = [name for name, value in result["common_t1w"].items() if value < 0.8]
    return result


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("refs", type=Path)
    args = parser.parse_args()
    result = evaluate(args.job, args.refs)
    write_json(args.job / "coverage.json", result)
    print(json.dumps(result["common_t1w"]))
