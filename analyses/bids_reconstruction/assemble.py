"""Build a private BIDS tree from verified conversions, never editing the archive."""

import csv
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from convert import (
    BIDS,
    PROJECT,
    ROLE,
    ROOT,
    SHORT_ECHO,
    check_workspace,
    dump,
    require,
    validate_subject,
)

KEEP = {
    "Manufacturer",
    "ManufacturersModelName",
    "MagneticFieldStrength",
    "MRAcquisitionType",
    "ScanningSequence",
    "SequenceVariant",
    "ScanOptions",
    "SequenceName",
    "PulseSequenceDetails",
    "SliceThickness",
    "SpacingBetweenSlices",
    "RepetitionTime",
    "EchoTime",
    "FlipAngle",
    "InversionTime",
    "PhaseEncodingDirection",
    "SliceTiming",
    "SliceEncodingDirection",
    "EffectiveEchoSpacing",
    "TotalReadoutTime",
    "ParallelReductionFactorInPlane",
    "PartialFourier",
    "AcquisitionMatrixPE",
    "ReconMatrixPE",
    "ImageType",
    "MultibandAccelerationFactor",
    "ConversionSoftware",
    "ConversionSoftwareVersion",
    "BandwidthPerPixelPhaseEncode",
    "DwellTime",
    "BaseResolution",
}


def export(base, subdir, source, stem, extra):
    require(Path(stem).name == stem, "Invalid archived stem")
    dst = base / subdir
    dst.mkdir(exist_ok=True)
    os.link(source, dst / (stem + ".nii.gz"))
    data = json.loads(source.with_suffix("").with_suffix(".json").read_text())
    sidecar = {k: v for k, v in data.items() if k in KEEP}
    if subdir == "fmap":
        for k in ("PhaseEncodingDirection", "SliceTiming", "RepetitionTime"):
            sidecar.pop(k, None)
        if stem.endswith("_phasediff"):
            sidecar.pop("EchoTime", None)
    dump(dst / (stem + ".json"), {**sidecar, **extra})


def events(base, stem, task, stop):
    run = stem.split("_run-")[1].split("_")[0]
    src = (
        PROJECT
        / "EVfiles"
        / base.name
        / "func"
        / (f"{base.name}_task-{ROLE[task]}_run-{run}_events.tsv")
    )
    if not src.is_file():
        return False
    with src.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    require(rows, "Empty event table")
    require(
        all(
            0 <= float(r["onset"]) < float(r["onset"]) + float(r["duration"]) <= stop for r in rows
        ),
        "Events outside run",
    )
    rows.sort(key=lambda row: float(row["onset"]))
    with (base / "func" / stem.replace("_bold", "_events.tsv")).open("w") as stream:
        writer = csv.DictWriter(
            stream,
            delimiter="\t",
            lineterminator="\n",
            fieldnames=["onset", "duration", "trial_type", "response_time"],
        )
        writer.writeheader()
        for row in rows:
            if row["response_time"].lower() in ("nan", "na", "", "null", "none"):
                row["response_time"] = "n/a"
            writer.writerow(row)
    return True


def build_subject(out, subject, paper_only):
    validate_subject(subject)
    stage = ROOT / "converted" / subject
    rows = json.loads((stage / "manifest.json").read_text())
    components = {r["role"]: stage / r["image"] for r in rows if r["role"] in ("P", "M")}
    magnitude, phase = components["M"], components["P"]
    a, b = nib.load(magnitude), nib.load(phase)
    require(
        a.shape == b.shape and np.allclose(a.affine, b.affine, atol=0.001), "GRE geometry mismatch"
    )
    require(
        np.isfinite(np.asanyarray(b.dataobj)).all() and np.ptp(np.asanyarray(b.dataobj)) > 0,
        "Invalid phase image",
    )
    mag_te = next(r["te"] for r in rows if r["role"] == "M")
    require(mag_te in (0.00519, 0.00765), "Unexpected magnitude TE")
    require(next(r["te"] for r in rows if r["role"] == "P") == 0.00765, "Unexpected phase TE")
    paired = mag_te == 0.00519
    base = out / subject
    base.mkdir()
    identifier = "gre" + subject.removeprefix("sub-")
    links, missing = [], []
    for r in rows:
        source = stage / r["image"]
        require(source.resolve().is_relative_to(stage.resolve()), "Unexpected image path")
        if r["role"] == "anat":
            export(base, "anat", source, r["stem"], {})
        if r["role"] != "func":
            continue
        stem = r["stem"]
        task = stem.split("_task-")[1].split("_")[0]
        if paper_only and task == "card":
            continue
        data = json.loads(source.with_suffix("").with_suffix(".json").read_text())
        original = json.loads((BIDS / subject / "func" / (stem + ".json")).read_text())
        require(
            data.get("AcquisitionTime") and data["AcquisitionTime"] == original["AcquisitionTime"],
            "Acquisition time mismatch",
        )
        require(
            data["RepetitionTime"] == 2 and data["EchoTime"] == 0.028, "Unexpected task protocol"
        )
        extra = {"TaskName": task}
        # The older IntendedFor list and run crosswalk apply to the reward tasks only.
        if task in ("affective", "informative"):
            links.append("bids::" + subject + "/func/" + stem + ".nii.gz")
            if paired:
                extra["B0FieldSource"] = identifier
        export(base, "func", source, stem, extra)
        img = nib.load(source)
        if not events(base, stem, task, img.shape[3] * img.header.get_zooms()[3]):
            missing.append(stem)
    if paired:
        require(subject == SHORT_ECHO and len(links) == 4, "Unexpected fieldmap assignment")
        export(base, "fmap", magnitude, subject + "_magnitude1", {"B0FieldIdentifier": identifier})
        export(
            base,
            "fmap",
            phase,
            subject + "_phasediff",
            {
                "EchoTime1": 0.00519,
                "EchoTime2": 0.00765,
                "IntendedFor": links,
                "B0FieldIdentifier": identifier,
            },
        )
    else:
        # BIDS requires a short-echo magnitude for a phasediff pair. Keep the original
        # GREs outside the raw inputs until a verified estimate can be staged.
        require(not paper_only, "Pilot must have the short-echo reference")
        raw = out / "sourcedata" / subject
        raw.mkdir(parents=True)
        export(raw, "fmap", magnitude, subject + "_magnitude2", {})
        export(
            raw, "fmap", phase, subject + "_phasediff", {"EchoTime1": 0.00519, "EchoTime2": 0.00765}
        )
    for path in base.glob("*/*.nii.gz"):
        # Staged links are to new, verified conversions only, never the backup.
        path.chmod(0o400)
    return {
        "task_targets": links,
        "missing_events": missing,
        "fieldmap": "phasediff" if paired else "echo2_only_in_sourcedata",
    }


def main(pilot):
    os.umask(0o077)
    check_workspace()
    target = ROOT / ("pilot-bids" if pilot else "bids")
    require(not target.exists(), "Refusing to replace an existing dataset")
    subjects = [SHORT_ECHO] if pilot else sorted(p.name for p in BIDS.glob("sub-*") if p.is_dir())
    require(len(subjects) == (1 if pilot else 24), "Unexpected cohort")
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        out = Path(tmp) / "dataset"
        out.mkdir()
        audit = {s: build_subject(out, s, pilot) for s in subjects}
        dump(
            out / "dataset_description.json",
            {
                "Name": "Rutgers high-resolution reward fMRI" + (" - SDC pilot" if pilot else ""),
                "BIDSVersion": "1.11.0",
                "DatasetType": "raw",
            },
        )
        (out / "participants.tsv").write_text("participant_id\n" + "\n".join(subjects) + "\n")
        (out / "README").write_text(
            "Private reconstruction of Rutgers reward fMRI from scanner DICOMs.\n"
            "Task names and run order follow archived BIDS labels, checked by series.\n"
            "Only populated EVfiles tables with matching task and run names were included.\n"
            "Missing events are unknown, not zero trials. Do not publish anatomical images.\n"
            "GRE pairs without a short-echo magnitude are retained in sourcedata only.\n"
        )
        if any(out.glob("sub-*/func/*events.tsv")):
            dump(
                out / "events.json",
                {
                    "trial_type": {
                        "Description": "Archived choice, feedback or missed-trial label."
                    },
                    "response_time": {"Description": "Archived response latency.", "Units": "s"},
                },
            )
        counts = Counter(p.name.split("_")[-1] for p in out.glob("sub-*/*/*.nii.gz"))
        counts["events"] = len(list(out.glob("sub-*/func/*events.tsv")))
        require(counts["bold.nii.gz"] == (4 if pilot else 135), "Unexpected run count")
        require(counts["T1w.nii.gz"] == len(subjects), "Incomplete anatomy")
        require(counts["events"] == (0 if pilot else 119), "Event inventory changed")
        require(
            counts["phasediff.nii.gz"] == counts["magnitude1.nii.gz"] == 1,
            "Unexpected number of standard phase pairs",
        )
        dump(ROOT / "audit" / (target.name + "_inventory.json"), audit)
        out.rename(target)
        print(dict(counts))


if __name__ == "__main__":
    if sys.argv[1:] not in (["pilot"], ["all"]):
        sys.exit("Choose pilot or all")
    main(sys.argv[1] == "pilot")
