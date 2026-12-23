"""Trace coverage on the functional T1 grid without truncating the anatomical ROIs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

from feat_queue import save_table
from feedback import TASKS, check
from pilot import SOURCES, load_rois, map_rois, one, read_bridge, voxels
from compare import to_anatomy


def field_of_view(native, target, transform):
    # Ignore mask intensities: a constant volume represents the run's entire grid.
    slab = sitk.Image(native.GetSize(), sitk.sitkUInt8) + 1
    slab.CopyInformation(native)
    return to_anatomy(slab, target, transform).T > 0


def counts(stages):
    slab, prep, mask, fit = stages
    return dict(
        total=slab.size,
        in_slab=slab.sum(),
        prepped=prep.sum(),
        supplied=mask.sum(),
        fitted=fit.sum(),
        in_slab_not_prepped=(slab & ~prep).sum(),
        prepped_outside_slab=(prep & ~slab).sum(),
        lost_before_film=(prep & ~mask).sum(),
        lost_at_film=(mask & ~fit).sum(),
    )


def film(folder, ref, prep):
    log = (folder / "logs/feat3_stats").read_text().splitlines()
    commands = [line.split() for line in log if "film_gls" in line and "--thr=" in line]
    check(
        commands
        and all("--thr=0" in cmd for cmd in commands)
        and float((folder / "absbrainthresh.txt").read_text()) == 0,
        "Unexpected FILM intensity threshold",
    )
    mask = voxels(folder / "mask.nii.gz", ref) > 0
    fit = voxels(folder / "stats/sigmasquareds.nii.gz", ref) > 0
    excluded = voxels(folder / "nonpositive.nii.gz", ref) > 0
    check(
        np.array_equal(mask, prep & ~excluded) and not (fit & ~mask).any(),
        "Unexpected change of support",
    )
    return mask, fit


def participant(job):
    sub, batch, expanded, guess = job
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    refs = batch / "refs"
    path = batch / "jobs" / sub / "derivatives" / sub
    first = (
        path / "func" / f"{sub}_task-affective_run-01_space-T1w_desc-brain_mask.nii.gz"
    )
    ref = nib.load(first)
    target = sitk.ReadImage(str(first))
    mni = sitk.ReadTransform(
        str(one(path / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5"))
    )
    labels = map_rois(
        load_rois(refs, one(refs, "*HOSPA*.nii.gz")),
        target,
        [mni],
        read_bridge(one(refs, "*xfm.h5")),
    )
    masks = {roi: np.where(labels[roi]) for roi in SOURCES}
    common = {}
    rows = []
    tasks = list(TASKS) + (["card"] if guess else [])
    for number, task in enumerate(tasks, start=1):
        source = guess if task == "card" else batch
        func = source / "jobs" / sub / "derivatives" / sub / "func"
        for run in (1, 2):
            key = f"{sub}_task-{task}_run-{run:02}_"
            native = sitk.ReadImage(
                str(func / (key + "space-run_desc-brain_mask.nii.gz"))
            )
            transform = sitk.ReadTransform(str(one(func, key + "from-run_to-T1w*.txt")))
            slab = field_of_view(native, target, transform)
            prep = voxels(func / (key + "space-T1w_desc-brain_mask.nii.gz"), ref) > 0
            name = f"{task}_{run}.feat"
            root = guess / "film24" if task == "card" else expanded
            mask, fit = film(root / sub / name, ref, prep)
            if task != "card":
                standard = film(batch / "feat-lsa" / sub / name, ref, prep)
                check(
                    np.array_equal(standard, (mask, fit)),
                    "Motion models differ in support",
                )
            for roi, idx in masks.items():
                stages = np.stack([v[idx] for v in (slab, prep, mask, fit)])
                rows.append(dict(subject=sub, roi=roi, run=name, **counts(stages)))
                common[roi] = stages & common.get(roi, True)
        if number >= len(TASKS):
            label = "six" if task == "card" else "four"
            for roi, stages in common.items():
                rows.append(dict(subject=sub, roi=roi, run=label, **counts(stages)))
    return rows


def audit(review, original, guess, out, workers):
    def ids(batch):
        return set(json.loads((batch / "participants.json").read_text()))

    ext = review / "extension21"
    secondary = ids(guess)
    jobs = [
        (sub, batch, root, guess if sub in secondary else None)
        for batch, root in [(original, review / "film24"), (ext, ext / "film24")]
        for sub in sorted(ids(batch))
    ]
    main = {j[0] for j in jobs}
    check(len(main) == len(jobs) and secondary <= main, "Unexpected participants")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = pd.DataFrame(
            row for rows in pool.map(participant, jobs) for row in rows
        )
    save_table(out, result)
    print(result.groupby("run")[["lost_before_film", "lost_at_film"]].sum())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("review", "original", "guess", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    audit(**vars(parser.parse_args()))
