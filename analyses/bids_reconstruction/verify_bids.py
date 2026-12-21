"""Verify the assembled tree, the event gaps, and agreement with the pilot."""

import json
import os
from collections import Counter

import nibabel as nib
import numpy as np

from convert import BIDS as ARCHIVED
from convert import ROOT, SHORT_ECHO

FIELD_ID = "gre" + SHORT_ECHO.removeprefix("sub-")
BIDS = ROOT / "bids"
PILOT = ROOT / "pilot-bids"
AUDIT = ROOT / "audit"


def check(test, reason):
    if not test:
        raise ValueError(reason)


def verify():
    inventory = json.loads((AUDIT / "bids_inventory.json").read_text())
    labels = {p.name for p in BIDS.glob("sub-*") if p.is_dir()}
    check(len(labels) == 24 and labels == set(inventory), "Subject inventory mismatch")
    matched_pilot = 0
    for f in PILOT.glob("sub-*/*/*"):
        other = BIDS / f.relative_to(PILOT)
        if f.suffix == ".json":
            check(
                json.loads(f.read_text()) == json.loads(other.read_text()), "Pilot sidecar mismatch"
            )
        elif f.name.endswith(".nii.gz"):
            check(f.samefile(other), "BIDS image differs from pilot")
            matched_pilot += 1
    check(matched_pilot == 7, "Expected identical T1w, two GRE and four BOLD images")

    runs, events, pairings, geometries = (Counter() for _ in range(4))
    timing = Counter()
    for label in sorted(labels):
        subject = BIDS / label
        inv = inventory[label]
        check(len(list(subject.glob("anat/*_T1w.nii.gz"))) == 1, "T1w missing")
        paired = (subject / "fmap").is_dir()
        gre = subject if paired else BIDS / "sourcedata" / label
        phase = gre / "fmap" / (label + "_phasediff.json")
        magnitude = gre / "fmap" / (label + ("_magnitude1.json" if paired else "_magnitude2.json"))
        p, m = (json.loads(f.read_text()) for f in (phase, magnitude))
        check("P" in p["ImageType"] and "M" in m["ImageType"], "GRE component conflict")
        check([p["EchoTime1"], p["EchoTime2"]] == [0.00519, 0.00765], "Echo times differ")
        check(m["EchoTime"] == p["EchoTime1" if paired else "EchoTime2"], "Magnitude TE conflict")
        check(all(f.with_suffix(".nii.gz").is_file() for f in (phase, magnitude)), "GRE missing")
        if paired:
            check(label == SHORT_ECHO, "Unexpected standard fieldmap")
            check(
                p["B0FieldIdentifier"] == m["B0FieldIdentifier"] == FIELD_ID, "Unexpected field ID"
            )
            check(set(p["IntendedFor"]) == set(inv["task_targets"]), "Mismatched targets")
        else:
            check(
                not any(k in d for d in (m, p) for k in ("B0FieldIdentifier", "IntendedFor")),
                "Stray fieldmap links",
            )
        pairings["standard" if paired else "long_echo_only"] += 1
        missing = set()
        for path in subject.glob("func/*_bold.nii.gz"):
            info = json.loads(path.with_suffix("").with_suffix(".json").read_text())
            task = info["TaskName"]
            check("_task-" + task + "_" in path.name, "Task mismatch")
            old = json.loads(
                (ARCHIVED / path.relative_to(BIDS).with_suffix("").with_suffix(".json")).read_text()
            )
            times, previous = (np.asarray(row["SliceTiming"]) for row in (info, old))
            check(np.array_equal(np.argsort(times), np.argsort(previous)), "Slice order changed")
            check(np.all((times >= 0) & (times < info["RepetitionTime"])), "Slice times outside TR")
            diff = float(np.max(np.abs(times - previous)))
            check(diff <= 0.002501, "Slice time discrepancy exceeds 2.5 ms")
            timing[f"{diff * 1000:.3f}ms"] += 1
            runs[task] += 1
            image = nib.load(path)
            geometry = "x".join(map(str, image.shape))
            geometries[task + ":" + geometry] += 1
            if task != "card":
                check(
                    image.shape == (128, 128, 30, 326)
                    and np.allclose(image.header.get_zooms(), [1.7578125, 1.7578125, 1.8, 2]),
                    "Unexpected reward geometry",
                )
                check(len(set(info["SliceTiming"])) == 30, "Check slice acceleration")
            check(
                info.get("B0FieldSource") == (FIELD_ID if paired and task != "card" else None),
                "Missing or unintended B0 association",
            )
            table = path.with_name(path.name.replace("_bold.nii.gz", "_events.tsv"))
            if table.exists():
                events[task] += 1
            else:
                missing.add(path.name.removesuffix(".nii.gz"))
        check(missing == set(inv["missing_events"]), "Missing-event manifest mismatch")
    check(runs == {"affective": 46, "informative": 46, "card": 43}, "Run counts differ")
    check(events == {"affective": 40, "informative": 39, "card": 40}, "Events counts differ")
    check(pairings == {"standard": 1, "long_echo_only": 23}, "Fieldmap count mismatch")
    return dict(
        subjects=len(labels),
        runs=runs,
        events=events,
        missing=runs - events,
        fieldmaps=pairings,
        pilot_images_identical=matched_pilot,
        grids=geometries,
        max_abs_slice_time_change_by_run=timing,
    )


if __name__ == "__main__":
    os.umask(0o077)
    result = verify()
    print(json.dumps(result))
