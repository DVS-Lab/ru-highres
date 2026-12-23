"""Build an isolated fMRIPrep input with a derived field in Hz, not a raw acquisition."""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

FIELD_ID = "greLong"
TASKS = ("affective", "informative")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sidecar(path):
    return path.with_suffix("").with_suffix(".json")


def phase_codes(image):
    # Only the specific centered, 12-bit Siemens encoding audited for this cohort.
    proxy = image.dataobj
    check((proxy.slope, proxy.inter) == (2.0, -4096.0), "Unknown phase calibration")
    data = proxy.get_unscaled()
    check(
        data.dtype.kind in "iu" and 0 <= data.min() < 100 and 4000 <= data.max() < 4096,
        "Unexpected stored phase range",
    )
    return data


def estimate(phase, magnitude, work, echo):
    p, m = (json.loads(sidecar(f).read_text()) for f in (phase, magnitude))
    check(p["Manufacturer"] == m["Manufacturer"] == "Siemens", "Not Siemens")
    check("P" in p["ImageType"] and "M" in m["ImageType"], "Wrong GRE components")
    check(p["EchoTime1"] == 0.00519 and p["EchoTime2"] == 0.00765, "Unexpected GRE protocol")
    check(m["EchoTime"] == p["EchoTime" + str(echo)], "Wrong magnitude echo")
    dt_ms = round(1000 * (p["EchoTime2"] - p["EchoTime1"]), 6)
    ph, mag = nib.load(phase), nib.load(magnitude)
    check(
        ph.shape == mag.shape
        and len(ph.shape) == 3
        and np.allclose(ph.affine, mag.affine, atol=0.001),
        "GRE geometry mismatch",
    )
    codes = phase_codes(ph)
    work.mkdir(mode=0o700)
    # Recomputing pixdim from a rounded oblique affine breaks FSL's exact grid check.
    stored = nib.Nifti1Image(codes, ph.affine, header=ph.header.copy())
    stored.header.set_slope_inter(1.0, 0.0)
    nib.save(stored, work / "codes.nii.gz")
    env = dict(os.environ, FSLOUTPUTTYPE="NIFTI_GZ", TMPDIR=str(work))
    fsl = Path(env["FSLDIR"])
    env["PATH"] = str(fsl / "share/fsl/bin") + ":" + env["PATH"]

    def run(tool, *args):
        subprocess.run([fsl / "bin" / tool, *args], cwd=work, env=env, check=True)

    run("bet", magnitude, "brain", "-f", "0.5", "-m")
    run("fslmaths", "brain", "-ero", "tight")
    run("fsl_prepare_fieldmap", "SIEMENS", "codes", "tight", "rad_s", str(dt_ms))
    rad = nib.load(work / "rad_s.nii.gz")
    check(
        rad.shape == ph.shape and np.allclose(rad.affine, ph.affine, atol=0.001),
        "Field geometry changed",
    )
    hz = rad.get_fdata() / (2 * np.pi)
    mask = nib.load(work / "tight.nii.gz").get_fdata() > 0
    check(np.isfinite(hz).all() and mask.any() and np.std(hz[mask]) > 0, "Invalid field")
    output = nib.Nifti1Image(hz.astype(np.float32), rad.affine, header=rad.header.copy())
    output.set_data_dtype(np.float32)
    nib.save(output, work / "field_hz.nii.gz")
    return {
        "MagnitudeEchoTime": m["EchoTime"],
        "DeltaTEms": dt_ms,
        "FSLVersion": (fsl / "etc/fslversion").read_text().strip(),
        "MaskFraction": float(np.mean(mask)),
        "FieldHzPercentiles1_50_99": np.percentile(hz[mask], [1, 50, 99]).tolist(),
    }


def stage(bids, subject, target, *, tasks=TASKS):
    check(tasks in (TASKS, ("card",)), "Unsupported task selection")
    check(re.fullmatch(r"sub-[a-zA-Z0-9]+", subject), "Invalid participant label")
    check(not target.resolve().is_relative_to(bids.resolve()), "Keep pilot outside raw data")
    check(not target.exists(), "Refusing to replace a previous pilot")
    raw = bids / subject
    gre = bids / "sourcedata" / subject / "fmap"
    phase = gre / (subject + "_phasediff.nii.gz")
    magnitude = gre / (subject + "_magnitude2.nii.gz")
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "stage"
        dataset = staged / "input"
        out = dataset / subject
        for d in ("anat", "func", "fmap"):
            (out / d).mkdir(parents=True)
        record = estimate(phase, magnitude, staged / "estimate", 2)
        write_json(staged / "estimate.json", record)
        write_json(
            dataset / "dataset_description.json",
            {
                "Name": "Experimental derived GRE field input for fMRIPrep",
                "BIDSVersion": "1.11.0",
            },
        )
        (dataset / "README").write_text(
            "Private processing adapter, NOT a raw scanner fieldmap or archival release.\n"
            "The Hz field is derived with FSL from a phase difference and TE2 magnitude.\n"
            "See ../estimate.json and ../estimate/ for provenance.\n"
        )
        (anat,) = (raw / "anat").glob("*_T1w.nii.gz")
        for f in (anat, sidecar(anat)):
            shutil.copyfile(f, out / "anat" / f.name)
        links = []
        for task in tasks:
            for run in ("01", "02"):
                src = raw / "func" / f"{subject}_task-{task}_run-{run}_bold.nii.gz"
                dst = out / "func" / src.name
                meta = json.loads(sidecar(src).read_text())
                check(
                    meta["TaskName"] == task
                    and "B0FieldSource" not in meta
                    and "IntendedFor" not in meta
                    and meta["PhaseEncodingDirection"] == "j-"
                    and np.isclose(meta["TotalReadoutTime"], 0.0438149),
                    "Unexpected BOLD input",
                )
                shutil.copyfile(src, dst)
                write_json(sidecar(dst), dict(meta, B0FieldSource=FIELD_ID))
                links.append("bids::" + dst.relative_to(dataset).as_posix())
                events = src.with_name(src.name.replace("_bold.nii.gz", "_events.tsv"))
                shutil.copyfile(events, dst.parent / events.name)
        shutil.copyfile(bids / "events.json", dataset / "events.json")
        mag = out / "fmap" / (subject + "_magnitude.nii.gz")
        field = out / "fmap" / (subject + "_fieldmap.nii.gz")
        shutil.copyfile(magnitude, mag)
        write_json(
            sidecar(mag),
            dict(json.loads(sidecar(magnitude).read_text()), B0FieldIdentifier=FIELD_ID),
        )
        shutil.copyfile(staged / "estimate/field_hz.nii.gz", field)
        write_json(
            sidecar(field),
            {
                "B0FieldIdentifier": FIELD_ID,
                "IntendedFor": links,
                "Units": "Hz",
                "Description": "Derived with FSL from GRE phasediff and TE2 magnitude",
            },
        )
        staged.rename(target)
    print(json.dumps(record))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bids", type=Path)
    parser.add_argument("subject")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.bids.resolve(), args.subject, args.target.resolve())
