"""Verify a completed derived-field run without exporting images or behavioral data."""

import argparse
import gzip
import json
import math
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from stage import FIELD_ID, TASKS, check, sidecar, write_json


def integrity(path, volumes):
    img = nib.load(path)
    check(len(img.shape) == 4 and img.shape[-1] == volumes, "Unexpected volume count")
    check(
        np.isfinite(img.affine).all() and np.isclose(img.header.get_zooms()[-1], 2),
        "Invalid geometry or TR",
    )
    proxy = img.dataobj
    check(np.isfinite([proxy.slope, proxy.inter]).all() and proxy.slope != 0, "Invalid scaling")
    size = math.prod(img.shape[:-1]) * proxy.dtype.itemsize
    with gzip.open(path, "rb") as f:
        f.seek(proxy.offset)
        for _ in range(volumes):
            buf = f.read(size)
            check(len(buf) == size, "Incomplete time series")
            data = np.frombuffer(buf, dtype=proxy.dtype)
            check(np.isfinite(data).all() and data.min() < data.max(), "Nonfinite or flat volume")
        check(not f.read(1), "Unexpected trailing bytes")
    return img


def resampling(record, id_, readout):
    lines = record.read_text().splitlines()
    check(
        any(s.startswith("* fieldmap : /work/") and f"fmapid-{id_}_" in s for s in lines)
        and "* pe_dir : j-" in lines
        and f"* ro_time : {readout}" in lines
        and any(s.startswith("* out_file : /") for s in lines),
        "Unverified fieldmap resampling",
    )


def verify(base, *, guessing=False, runs=(1, 2), spatial_only=False):
    from scipy.ndimage import binary_erosion

    check((base / "logs/pilot.exit").read_text().strip() == "0", "fMRIPrep not complete")
    inputs = base / "pilot/input"
    (source,) = inputs.glob("sub-*")
    sub = source.name
    out = base / "derivatives" / sub
    wf = base / "work/fmriprep_26_0_wf" / (sub.replace("-", "_") + "_wf")
    report = out.with_suffix(".html").read_text()
    tasks = ("card",) if guessing else TASKS
    check(runs == (1, 2) or (guessing and runs in ((1,), (2,))), "Invalid run selection")
    frame_map = base / "spatial-only.json"
    check(frame_map.exists() == spatial_only, "Unexpected spatial-only input")
    if spatial_only:
        manifest = json.loads(frame_map.read_text())
        check(guessing and runs == (1, 2) and manifest["spatial_only"] is True,
              "Unexpected gap audit")
        indices = manifest["indices"]
        check(len(indices) == 2, "Missing frame indices")
    expected = {f"{sub}_task-{task}_run-{i:02}_bold.nii.gz" for task in tasks for i in runs}
    check(
        report.count("Susceptibility distortion correction: FMB (fieldmap-based)") == len(expected),
        "Missing fieldmap-based summary in final report",
    )
    path = source / "fmap" / (sub + "_fieldmap.nii.gz")
    meta = json.loads(sidecar(path).read_text())
    series = sorted(source.glob("func/*_bold.nii.gz"))
    check(
        {s.name for s in series} == expected
        and meta["B0FieldIdentifier"] == FIELD_ID
        and meta["Units"] == "Hz"
        and set(meta["IntendedFor"])
        == {"bids::" + p.relative_to(inputs).as_posix() for p in series},
        "Unexpected fieldmap targets",
    )
    (pre,) = out.glob("fmap/*_desc-preproc_fieldmap.nii.gz")
    result = json.loads(sidecar(pre).read_text())
    check(
        result["B0FieldIdentifier"] == FIELD_ID and result["Units"] == "Hz",
        "Wrong fieldmap or units",
    )
    img = nib.load(pre)
    raw = nib.load(path)
    check(np.allclose(img.affine, raw.affine, atol=0.0001), "Field grid changed")
    (maskfile,) = out.glob("fmap/*_desc-brain_mask.nii.gz")
    common = (nib.load(maskfile).get_fdata() > 0) & (
        nib.load(base / "pilot/estimate/tight.nii.gz").get_fdata() > 0
    )
    stats = {}
    for name, mask in (("all", common), ("interior", binary_erosion(common))):
        a, b = raw.get_fdata()[mask], img.get_fdata().squeeze()[mask]
        check(a.size and np.isfinite(b).all() and np.std(a) > 0 and np.std(b) > 0, "Bad field")
        corr = float(np.corrcoef(a, b)[0, 1])
        check(corr > 0, "Review field polarity")
        stats[name] = {
            "r": corr,
            "slope": float(np.polyfit(a, b, 1)[0]),
            "abs_difference_hz_p50_p95": np.percentile(abs(a - b), [50, 95]).tolist(),
        }
    summary = {"field_agreement": stats, "runs": {}}
    for f in series:
        stem = f.name.removesuffix("_bold.nii.gz")
        key = stem.removeprefix(sub + "_")
        info = json.loads(sidecar(f).read_text())
        trt = info["TotalReadoutTime"]
        check(
            info["B0FieldSource"] == FIELD_ID and info["PhaseEncodingDirection"] == "j-",
            "Wrong source",
        )
        apply = wf / ("bold_apply_" + key.replace("-", "_") + "_wf")
        func = out / "func"
        n = nib.load(f).shape[-1]
        if spatial_only:
            kept = np.array(indices[int(key[-2:]) - 1])
            check(
                kept.shape == (n,) and kept.dtype.kind in "iu" and 200 < n < 272
                and kept[0] == 0 and kept[-1] == 271 and np.all(np.diff(kept) > 0),
                "Invalid spatial-only index",
            )
            hdr = json.loads((func / (stem + "_space-T1w_desc-preproc_bold.json")).read_text())
            check(not hdr.get("SliceTimingCorrected", False) and "SliceTiming" not in info,
                  "Interpolation across gaps")
        else:
            check(n == (272 if guessing else 326), "Unexpected run length")
        for space, node in (
            ("", "bold_native_wf/boldref_bold"),
            ("_space-T1w", "bold_anat_wf/resample"),
        ):
            resampling(apply / node / "_report/report.rst", FIELD_ID, trt)
            output = integrity(func / (stem + space + "_desc-preproc_bold.nii.gz"), n)
            mask_space = space or "_space-run"
            mask_img = nib.load(func / (stem + mask_space + "_desc-brain_mask.nii.gz"))
            check(
                output.shape[:3] == mask_img.shape
                and np.allclose(output.affine, mask_img.affine, atol=1e-4),
                "BOLD and mask do not share a grid",
            )
        conf = func / (stem + "_desc-confounds_timeseries.tsv")
        check(len(conf.read_text().splitlines()) == n + 1, "Confounds length mismatch")
        (hz,) = apply.glob("bold_native_wf/boldref_fmap/*fieldmaprec.nii.gz")
        grid = nib.load(hz)
        mask_img = nib.load(func / (stem + "_space-run_desc-brain_mask.nii.gz"))
        check(np.allclose(grid.affine, mask_img.affine, atol=1e-4), "Native field grid mismatch")
        masked = grid.get_fdata().squeeze()[mask_img.get_fdata() > 0]
        check(
            masked.size and np.isfinite(masked).all() and np.std(masked) > 0,
            "Invalid reconstructed field",
        )
        shifts = np.abs(masked) * trt * grid.header.get_zooms()[1]
        summary["runs"][key] = {
            "volumes_per_space": n,
            "shift_mm_p50_p95": np.percentile(shifts, [50, 95]).tolist(),
        }
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    result = verify(args.workspace)
    write_json(args.workspace / "checks.json", result)
    print(json.dumps(result))
