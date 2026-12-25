"""Fail closed before staging a verified single game from an overlong acquisition."""

import os
from pathlib import Path
import shutil
import json
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from scipy.io import loadmat
from audit_missing import relative_start, scan_clock
from source_audit import files
from feedback import check
from guess_film import events
from prepare import js, digest
from verify import integrity
from stage import write_json, FIELD_ID


def align(starts, clocks):
    # Learn a common clock offset on independent main-task anchors only.
    check(
        len(starts) == 5
        and len(clocks) == 6
        and np.all(np.diff(starts) > 0)
        and np.all(np.diff(clocks) > 0),
        "Unordered anchors",
    )
    delta = np.subtract(starts, clocks[:5])
    offset = np.median(delta[:4])
    errors = delta - offset
    check(np.max(abs(errors)) < 2, "Clock mismatch")
    distances = np.abs(starts[-1] - offset - np.array(clocks))
    check(
        np.argmin(distances) == 4 and np.sort(distances)[1] > 500,
        "Ambiguous assignment",
    )
    check(clocks[-1] - clocks[-2] > 544 + 2, "Possible restart in retained window")
    return errors, distances


def build_events(raw):
    rows = []
    for r in raw.itertuples():
        if r.lapse:
            rows.append([r.decisionphase_onset, 2, "missed_trial", np.nan])
        else:
            rows.append([r.decisionphase_onset, r.RT + 0.5, "choice", r.RT + 0.5])
            rows.append(
                [
                    r.feedback_onset,
                    0.75,
                    {1: "loss", 2: "neutral", 3: "gain"}[r.outcome],
                    np.nan,
                ]
            )
    return pd.DataFrame(
        rows, columns=["onset", "duration", "trial_type", "response_time"]
    )


def inspect(root):
    paths = []
    for p in root.glob("*/*"):
        if (
            not p.is_dir()
            or "bold" not in p.name.lower()
            or "registration" in p.name.lower()
        ):
            continue
        group = files(p)
        for q in group if p.name.endswith("_11") else group[:1]:
            ds = pydicom.dcmread(
                q,
                stop_before_pixels=True,
                specific_tags=[
                    "SeriesNumber",
                    "AcquisitionTime",
                    "StudyInstanceUID",
                    "SeriesInstanceUID",
                    "PatientID",
                    "InstanceNumber",
                    "RepetitionTime",
                ],
            )
            paths.append((int(ds.SeriesNumber), int(ds.InstanceNumber), q, ds))
    paths.sort()
    check(
        len({(v.StudyInstanceUID, v.PatientID) for _, _, _, v in paths}) == 1,
        "Mixed session",
    )
    check(len({v.SeriesInstanceUID for _, _, _, v in paths}) == 5, "Unexpected series")
    scan = {k: scan_clock(v) + 2 for k, i, q, v in paths if i == 1}
    check(sorted(scan) == [7, 8, 9, 10, 11], "Unexpected run order")
    last = [(i, q, v) for k, i, q, v in paths if k == 11]
    check([i for i, q, v in last] == list(range(1, 327)), "Broken sequence")
    diff = np.diff([scan_clock(v) + i * 2 for i, q, v in last])
    check(np.max(np.abs(diff - 2)) < 0.02, "Acquisition gap")
    return list(scan.values()), [q for i, q, v in last], diff


def main():
    s = os.environ["SUB"]
    o, h, base, beh = [Path(os.environ[k]) for k in ["O", "H", "MAIN", "BEHAV"]]
    num = s[4:]
    check(base.name == s and num.isdigit(), "Private participant root")
    root = Path(os.environ["T2"]) / (os.environ["RU_DICOM_PREFIX"] + num)
    starts, paths, dt = inspect(root)
    source = beh / num
    logs = list(source.glob(num + "_*feedback_*.mat"))
    anchors = sorted(relative_start(loadmat(f, simplify_cells=True)) for f in logs)
    cards = [source / f"{num}_GuessingGame{i}.mat" for i in (1, 2)]
    first, second = [loadmat(p, simplify_cells=True) for p in cards]
    clocks = anchors + [relative_start(first), relative_start(second)]
    errors, dist = align(starts, clocks)
    print("Residuals, nearest alternatives", errors.round(3), dist.round(2), flush=True)
    check(
        543 < first["run_time"] < 545 and second["run_time"] < 544,
        "Review run boundaries",
    )
    raw = pd.DataFrame(first["data"])
    ev = build_events(raw)
    label = events(raw, ev, 1)
    evbase = beh / "EV_files_GuessingGame" / num / "run1"
    for code in ("gain", "neutral", "loss", "choice", "lapse"):
        ref = np.loadtxt(evbase / (code + ".txt"), ndmin=2)
        m = ev[ev.trial_type == ("missed_trial" if code == "lapse" else code)]
        np.testing.assert_allclose(m.onset, ref[:, 0], rtol=0, atol=1e-4)
    check((o / "convert.exit").read_text().strip() == "0", "Conversion")
    src = o / "convert/series.nii.gz"
    image = integrity(src, 326)
    meta = js(src.with_name("series.json"))
    prior = base / "pilot/input" / s
    for path in (prior / "func").glob("*bold.json"):
        prev = js(path)
        for k in [
            "EchoTime",
            "RepetitionTime",
            "PhaseEncodingDirection",
            "TotalReadoutTime",
            "FlipAngle",
            "SliceThickness",
        ]:
            check(prev[k] == meta[k], "Acquisition mismatch")
        np.testing.assert_allclose(prev["SliceTiming"], meta["SliceTiming"], atol=0.01)
    check(
        image.shape == (128, 128, 30, 326) and meta["SeriesNumber"] == 11,
        "Series mismatch",
    )
    (dcmdir,) = set(p.parent for p in paths)
    check(len(list(dcmdir.glob("*.dcm"))) == 326, "Source count")
    job = o / "jobs" / s
    inputs = job / "pilot/input"
    dest = inputs / s
    func = dest / "func"
    func.mkdir(parents=True)
    (job / "logs").mkdir()
    for name in ["anat", "fmap"]:
        shutil.copytree(prior / name, dest / name)
    for name in ["dataset_description.json", "README", "events.json"]:
        shutil.copyfile(prior.parent / name, inputs / name)
    shutil.copytree(base / "pilot/estimate", job / "pilot/estimate")
    shutil.copyfile(base / "pilot/estimate.json", job / "pilot/estimate.json")
    for name in ["anat"]:
        shutil.copytree(base / "derivatives" / s / name, job / "anatomy" / s / name)
    shutil.copyfile(
        base / "derivatives/dataset_description.json",
        job / "anatomy/dataset_description.json",
    )
    stem = s + "_task-card_run-01"
    target = func / (stem + "_bold.nii.gz")
    nib.save(image.slicer[:, :, :, :272], target)
    trimmed = integrity(target, 272)
    np.testing.assert_array_equal(trimmed.affine, image.affine)
    np.testing.assert_array_equal(
        np.asarray(trimmed.dataobj), np.asarray(image.dataobj)[..., :272]
    )
    write_json(
        func / (stem + "_bold.json"),
        dict(
            {k: meta[k] for k in prev if k not in ["B0FieldSource", "TaskName"]},
            B0FieldSource=FIELD_ID,
            TaskName="card",
        ),
    )
    ev.to_csv(func / (stem + "_events.tsv"), sep="\t", index=False, na_rep="n/a")
    fmap = dest / "fmap" / (s + "_fieldmap.json")
    field = js(fmap)
    check(field["B0FieldIdentifier"] == FIELD_ID, "Field identifier")
    field["IntendedFor"] = ["bids::" + str(target.relative_to(inputs))]
    fmap.write_text(json.dumps(field, indent=2))
    label.to_csv(job / "labels.tsv", sep="\t", index=False, na_rep="n/a")
    tracked = (
        paths
        + logs
        + cards
        + list(evbase.glob("*.txt"))
        + [src, target, prior / "fmap" / (s + "_fieldmap.nii.gz")]
    )
    write_json(job / "sources.json", {str(p): digest(p) for p in tracked})
    write_json(
        job / "timing.json",
        dict(
            residual_s=errors.tolist(),
            distances_s=dist.tolist(),
            nominal_tr=2,
            interval_median=float(np.median(dt)),
            interval_range=[float(dt.min()), float(dt.max())],
            restart_s=clocks[-1] - clocks[-2],
            end_s=float((ev.onset + ev.duration).max()),
            kept=272,
            discarded=54,
        ),
    )
    print("Staged", len(label), len(ev), flush=True)


if __name__ == "__main__":
    main()
