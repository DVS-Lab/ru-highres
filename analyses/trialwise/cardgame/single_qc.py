"""Verify one staged acquisition before running the existing unsmoothed model."""

import os
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from PIL import Image
from verify import verify
from padded_qc import verify_padding
from feedback import check
from guess_film import fit
from manuscript_stats import tsv
from pilot import nuisance
from prepare import digest, js
from stage import write_json
from stage_card import panel


def main():
    check(
        os.access(os.environ.get("FSLTCLSH", ""), os.X_OK)
        and os.environ.get("FSLOUTPUTTYPE") == "NIFTI_GZ",
        "Source fsl.sh before starting FEAT",
    )
    o, w, b, v, base = [Path(os.environ[k]) for k in ["O", "W", "B", "V", "MAIN"]]
    s = os.environ["SUB"]
    job = o / "jobs" / s
    stop = time.monotonic() + 7200
    while not (o / "prep.exit").exists():
        check(time.monotonic() < stop, "Preprocessing did not finish in two hours")
        time.sleep(15)
    check((o / "prep.exit").read_text().strip() == "0", "Review preprocessing")
    check(
        all(digest(Path(p)) == value for p, value in js(job / "sources.json").items()),
        "Source changed",
    )
    check(
        digest(job / "anatomy" / s / "anat" / (s + "_desc-preproc_T1w.nii.gz"))
        == digest(base / "derivatives" / s / "anat" / (s + "_desc-preproc_T1w.nii.gz")),
        "Anatomy changed",
    )
    info = verify(job, guessing=True, runs=(1,))
    verify_padding(job, tasks=("card",), runs=("01",))
    func = job / "derivatives" / s / "func"
    stem = s + "_task-card_run-01"
    root = stem + "_space-T1w_desc-"
    meta = js(func / (root + "preproc_bold.json"))
    check(meta["SliceTimingCorrected"] and 0 <= meta["StartTime"] < 2, "Slice timing")
    _, fd, _ = nuisance(func / (stem + "_desc-confounds_timeseries.tsv"), volumes=272)
    ref = nib.load(v / "film24" / s / "affective_1.feat/mask.nii.gz")
    mask = nib.load(func / (root + "brain_mask.nii.gz"))
    check(
        mask.shape == ref.shape and np.allclose(mask.affine, ref.affine, atol=1e-4),
        "Grid",
    )
    grid = np.load(w / "cache" / s / "regions.npz")
    ij = np.rint(grid["xyz"] / ref.header.get_zooms()[:3]).astype(int)
    valid = mask.get_fdata()[tuple(ij.T)] > 0
    rois = ["ventral", "anterior", "dorsal", "posterior", "V1V2"]
    frac = {k: float(valid[grid[k]].mean()) for k in rois}
    info.update(
        mean_fd=float(fd.mean()),
        high_fd=int(sum(fd > 0.5)),
        retention=frac,
        stc=meta["StartTime"],
    )
    write_json(job / "checks.json", info)
    print("field, FD, support", info, flush=True)
    check(
        sum(fd > 0.5) <= 54 and min(frac.values()) >= 0.5, "Review motion or coverage"
    )
    rows = tsv(job / "labels.tsv")
    check(
        len(rows) == 45 and min(sum(rows.outcome == k) for k in [1, 3]) >= 5, "Labels"
    )
    (o / "labels").mkdir(exist_ok=True)
    shutil.copyfile(job / "labels.tsv", o / "labels" / (s + "_1.tsv"))
    write_json(o / "sources.json", {s: dict(batch=str(b), model=str(v / "film24"))})
    write_json(job / "status.json", dict(step="complete"))
    out = o / "film24" / s / "card_1.feat"
    if not (out / "checked.json").exists():
        fit(o, o / "film24", s, 1, single=True)
    tag = js(out / "checked.json")
    check(
        tag["realignment_terms"] == 24
        and tag["volumes"] == 272
        and tag["trials"] == rows.outcome.count(),
        "Trial estimate count",
    )
    trials = tsv(out / "trials.tsv")
    np.testing.assert_array_equal(trials.trial, rows.dropna(subset=["outcome"]).trial)
    np.testing.assert_allclose(trials.onset, rows.dropna(subset=["outcome"]).onset)
    np.testing.assert_array_equal(trials.pe, np.arange(1, len(trials) + 1))
    fitted = valid.copy()
    for key in ["mask", "mean_func", "stats/sigmasquareds"]:
        fitted &= nib.load(out / (key + ".nii.gz")).get_fdata()[tuple(ij.T)] > 0
    anat = nib.load(job / "anatomy" / s / "anat" / (s + "_desc-preproc_T1w.nii.gz"))
    t1 = resample_from_to(anat, ref, order=1).get_fdata(dtype=np.float32)
    mean = nib.load(out / "mean_func.nii.gz").get_fdata()
    im = panel(t1, mean, ij, grid)
    Image.fromarray(im).resize((512, 352)).save(o / "overlay.jpg", quality=95)
    result = {k: float(fitted[grid[k]].mean()) for k in rois}
    print(
        "Fitted retention",
        result,
        "df",
        tag["dof"],
        "trials",
        tag["trials"],
        flush=True,
    )
    check(min(result.values()) >= 0.5, "Review fitted support")
    write_json(
        o / "fit_check.json", dict(fitted=result, df=tag["dof"], trials=tag["trials"])
    )


if __name__ == "__main__":
    main()
