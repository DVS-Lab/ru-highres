"""Reconvert only manifest-selected series. All logs stay in the restricted workspace."""

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

ROOT = Path(os.environ["RU_REBUILD"]).resolve()
PROJECT = Path(os.environ["RU_ARCHIVED_PROJECT"]).resolve()
SOURCES = Path(os.environ["RU_DICOM_ROOT"]).resolve()
PREFIX = os.environ["RU_DICOM_PREFIX"]
SHORT_ECHO = os.environ["RU_SHORT_ECHO"]
INFO = Path(os.environ["RU_HEUDICONV"]).resolve()
BIDS = PROJECT / "bids"
ROLE = {"affective": "aff", "informative": "inf", "card": "cardgame"}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def validate_subject(subject):
    require(
        re.fullmatch(r"sub-[A-Za-z0-9]+", subject) and (BIDS / subject).is_dir(),
        "Not an archived subject",
    )


def check_workspace():
    require(all(p.is_dir() for p in (BIDS, INFO, SOURCES)), "Check input directories")
    require(ROOT.is_dir() and not (ROOT.stat().st_mode & 0o077), "Use a private rebuild root")
    for source in (PROJECT, INFO, SOURCES, Path(__file__).resolve().parent):
        require(
            not ROOT.is_relative_to(source) and not source.is_relative_to(ROOT),
            "Keep the workspace separate from source data and scripts",
        )
    validate_subject(SHORT_ECHO)
    for subdir in ("audit", "logs", "tmp", "converted"):
        d = ROOT / subdir
        require(not d.is_symlink(), "Unexpected workspace symlink")
        d.mkdir(mode=0o700, exist_ok=True)


def series(subject):
    info = INFO / subject[4:] / "info"
    groups = json.loads((info / "filegroup.json").read_text())
    with (info / "dicominfo.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    files = {}
    for path in (BIDS / subject).glob("*/*.json"):
        if path.name.endswith(("_bold.json", "_T1w.json")):
            n = json.loads(path.read_text())["SeriesNumber"]
            require(n not in files, "Duplicate archived run assignment")
            files[n] = path
    ignored = []
    for row in rows:
        key = row["series_id"]
        n = int(key.split("-")[0])
        is_gre = "gre_field" in row["protocol_name"].lower()
        if not is_gre and n not in files:
            ignored.append({"series": n, "volumes": int(row["dim4"])})
            continue
        paths = [SOURCES.joinpath(*Path(f).parts[2:]) for f in groups[key]]
        folder = paths[0].parent.resolve()
        require(folder.is_relative_to(SOURCES), "Source outside authorized backup")
        require(
            folder.parts[len(SOURCES.parts)] == PREFIX + subject[4:],
            "Participant manifest mismatch",
        )
        require(set(paths) == set(folder.glob("*.dcm")), "Unexpected DICOM files")
        yield n, folder, files.pop(n, None), is_gre
    require(not files, "Unmatched archived series")
    dump(ROOT / "audit" / (subject + "_not_selected.json"), ignored)


def header(path):
    return nib.load(path).header


def convert(subject):
    final = ROOT / "converted" / subject
    if (final / "manifest.json").exists():
        return
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        stage = Path(tmp) / subject
        stage.mkdir()
        entries = []
        for n, folder, source, gre in series(subject):
            dest = stage / str(n)
            dest.mkdir()
            with (dest / "dcm2niix.log").open("w") as log:
                subprocess.run(
                    [
                        "dcm2niix",
                        "-g",
                        "i",
                        "-d",
                        "0",
                        "-b",
                        "y",
                        "-ba",
                        "y",
                        "-z",
                        "y",
                        "-f",
                        "series",
                        "-o",
                        str(dest),
                        str(folder),
                    ],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            images = list(dest.glob("*.nii.gz"))
            require(len(images) == 1, "Not one NIfTI per source series")
            image = images[0]
            js = image.with_suffix("").with_suffix(".json")
            data = json.loads(js.read_text())
            require(data["SeriesNumber"] == n, "Series number changed")
            h = header(image)
            record = {"series": n, "image": str(image.relative_to(stage))}
            if gre:
                tags = pydicom.dcmread(
                    next(folder.glob("*.dcm")),
                    stop_before_pixels=True,
                    specific_tags=["EchoTime", "ImageType", (0x0029, 0x1020)],
                )
                times = dict(
                    re.findall(rb"alTE\[([01])\]\s*=\s*([0-9]+)", tags[(0x0029, 0x1020)].value)
                )
                require(times == {b"0": b"5190", b"1": b"7650"}, "Unexpected GRE protocol")
                role = tags.ImageType[2]
                require(role in ("P", "M") and role in data["ImageType"], "GRE component conflict")
                require(np.isclose(data["EchoTime"] * 1000, float(tags.EchoTime)), "Echo mismatch")
                record.update(role=role, te=data["EchoTime"])
            else:
                old = json.loads(source.read_text())
                prev = header(source.with_suffix(".nii.gz"))
                require(prev.get_data_shape() == h.get_data_shape(), "Shape changed")
                require(
                    np.allclose(prev.get_best_affine(), h.get_best_affine(), atol=0.001),
                    "Archived grid mismatch",
                )
                record.update(
                    role="anat" if source.name.endswith("_T1w.json") else "func", stem=source.stem
                )
                if record["role"] == "func":
                    require(
                        data["PhaseEncodingDirection"] == old["PhaseEncodingDirection"] == "j-",
                        "Phase encoding changed",
                    )
                    require(
                        abs(data["TotalReadoutTime"] - old["TotalReadoutTime"]) < 1e-5,
                        "Unexpected readout time",
                    )
                    require(len(data["SliceTiming"]) == h.get_data_shape()[2], "Incomplete timing")
            entries.append(record)
        roles = Counter(r["role"] for r in entries)
        require(
            roles["P"] == roles["M"] == roles["anat"] == 1 and roles["func"] > 0,
            "Incomplete anatomy or fieldmap",
        )
        dump(stage / "manifest.json", entries)
        stage.rename(final)


if __name__ == "__main__":
    os.umask(0o077)
    check_workspace()
    subjects = sys.argv[1:] or sorted(p.name for p in BIDS.glob("sub-*") if p.is_dir())
    failed = 0
    for sub in subjects:
        validate_subject(sub)
        try:
            convert(sub)
        except Exception as exc:
            import traceback

            (ROOT / "logs" / (sub + "_error.log")).write_text(traceback.format_exc())
            print("conversion failed:", type(exc).__name__, flush=True)
            failed += 1
        else:
            print("verified conversion", flush=True)
    sys.exit(int(bool(failed)))
