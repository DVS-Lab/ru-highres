"""Check whole DICOM bytes and instance identities across authorized study copies."""

import json
import os
from pathlib import Path
import pydicom
from prepare import digest
from source_audit import files
from feedback import check


def inventory(root):
    found = {}
    for folder in root.glob("*/*CARD*"):
        for p in files(folder):
            ds = pydicom.dcmread(
                p,
                stop_before_pixels=True,
                specific_tags=[
                    "InstanceNumber",
                    "SeriesNumber",
                    "SeriesInstanceUID",
                    "SOPInstanceUID",
                ],
            )
            key = (int(ds.SeriesNumber), int(ds.InstanceNumber))
            check(key not in found, "Duplicate DICOM position")
            found[key] = (str(ds.SeriesInstanceUID), str(ds.SOPInstanceUID), digest(p))
    check(len(found) > 0, "No candidate images")
    return found


def main():
    o = Path(os.environ["O"])
    label = os.environ["RU_DICOM_PREFIX"] + os.environ["MISSING_LABEL"]
    roots = [Path(os.environ[k]) for k in ("T2", "T")]
    roots += sorted(
        Path(os.environ["SNAPSHOTS"]).glob("*/*/*/20*/backup/data/sourcedata/Tensors")
    )
    reference = inventory(roots[0] / label)
    summary = []
    for root in roots:
        other = reference if root == roots[0] else inventory(root / label)
        missing = sorted(set(reference) - set(other))
        new = sorted(set(other) - set(reference))
        mismatch = sorted(
            k for k in set(other) & set(reference) if reference[k] != other[k]
        )
        summary.append(
            dict(count=len(other), missing=missing, new=new, mismatch=mismatch)
        )
        print(len(other), len(missing), len(new), len(mismatch), flush=True)
    (o / "duplicates.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    main()
