"""Read-only cross-check of fitted FSFs, sampling metadata and scanner settings."""

import os
import re
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import nibabel as nib
import pandas as pd
import pydicom
from nibabel.nicom.csareader import get_csa_header
from feedback import check
from prepare import js
from source_audit import files
from gap_stage import paths, cohort
from study import put


def fsf(path):
    raw = path.read_text(errors="replace")

    def number(name):
        values = re.findall(r"(?m)^\s*set\s+fmri\(" + name + r'\)\s+"?([0-9.]+)', raw)
        check(len(values) == 1, "Missing or ambiguous FEAT setting")
        return float(values[0])

    return number("tr"), number("npts")


def archived(s):
    folder = Path(os.environ["ARCHIVE_FSL"]) / s
    rows = []
    for kind, pat in [
        ("setup", "L1_*model-01*.fsf"),
        ("fitted", "L1_*model-01*.feat/design.fsf"),
    ]:
        for f in folder.glob(pat):
            tr, n = fsf(f)
            rows.append(dict(subject=s, kind=kind, tr=tr, n=n))
    return rows


def current(s):
    o, prev, g, rec, w = paths()
    folder = Path(os.environ["T2"]) / (os.environ["RU_DICOM_PREFIX"] + s[4:])
    scans = sorted(
        [
            p
            for p in folder.glob("*/*")
            if p.is_dir()
            and "bold" in p.name.lower()
            and "registration" not in p.name.lower()
        ],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    cache = w / "cache" / s
    src = list(js(cache / "sources.json"))
    meta = js(cache / "done.json")
    rows = []
    for k, scan in enumerate(scans, 1):
        ff = files(scan)
        tags = [pydicom.dcmread(ff[i], stop_before_pixels=True) for i in [0, -1]]
        tr = [float(x.RepetitionTime) * 0.001 for x in tags]
        private = [get_csa_header(x, "series")["tags"] for x in tags]
        sar = [
            d["SARMostCriticalAspect"]["items"]
            for d in private
            if "SARMostCriticalAspect" in d
        ]
        effective = [
            get_csa_header(x, "image")["tags"]
            .get("RepetitionTimeEffective", {})
            .get("items", [])
            for x in tags
        ]
        if k <= 4:
            (entry,) = [v for v in meta if v["scan"] == k]
            key = entry["key"]
            task, i = key.split("_")
            name = f"{s}_task-{task}_run-{int(i):02}_bold.json"
            (side,) = [Path(a) for a in src if a.endswith(name)]
            (model,) = [
                Path(a).parent
                for a in src
                if a.endswith(key + ".feat/design.mat") and "film24" in a
            ]
        else:
            task = "card"
            base = o if s == cohort()[0] else (rec if s == os.environ["SUB"] else g)
            side = (
                base
                / "jobs"
                / s
                / "pilot/input"
                / s
                / "func"
                / f"{s}_task-card_run-{k - 4:02}_bold.json"
            )
            model = None if base == o else base / "film24" / s / f"card_{k - 4}.feat"
        info = js(side)
        img = nib.load(side.with_suffix(".nii.gz"))
        check(img.header.get_xyzt_units()[1] == "sec", "NIfTI units")
        if "SeriesNumber" in info:
            check(
                int(info["SeriesNumber"]) == int(tags[0].SeriesNumber), "Wrong sidecar"
            )
        row = dict(
            subject=s,
            task=task,
            scan=k,
            scanner=tr[0],
            end=tr[1],
            json=info["RepetitionTime"],
            image=img.header.get_zooms()[-1],
            frames=img.shape[-1],
            effective=sum(bool(v) for v in effective),
            sar=float(getattr(tags[0], "SAR", np.nan)),
            sar_end=float(getattr(tags[1], "SAR", np.nan)),
            critical=sar[0][0] if sar and sar[0] else np.nan,
            aspect=sar[0][1] if sar and len(sar[0]) > 1 else np.nan,
            angle=float(tags[0].FlipAngle),
            duration=float(tags[0].EchoTime),
        )
        if model:
            fitted, length = fsf(model / "design.fsf")
            filtered = nib.load(model / "filtered_func_data.nii.gz")
            row.update(
                fsf=fitted,
                filtered=filtered.header.get_zooms()[-1],
                correct_length=length == img.shape[-1] == filtered.shape[-1],
            )
        rows.append(row)
    return rows


def main():
    o, prev, _, _, w = paths()
    old = sys.argv[1] == "archive"
    with ProcessPoolExecutor(3) as pool:
        a = pd.DataFrame(
            sum(
                pool.map(
                    archived if old else current, js(w / "groups.json")["screen19"]
                ),
                [],
            )
        )
    a.to_csv(o / (sys.argv[1] + "_fsf.tsv"), sep="\t", index=False)
    if old:
        z = (
            a.groupby(["kind", "n", "tr"])
            .agg(files=("subject", "size"), people=("subject", "nunique"))
            .reset_index()
        )
        put("legacy_fsf", z)
    else:
        q = a[a.fsf.notna()]
        expected = 6 * len(js(w / "groups.json")["screen19"]) - 1
        check(len(a) == expected and len(q) == expected - 2, "Review schedule")
        for field in ("scanner", "end", "json", "image", "fsf", "filtered"):
            check(
                (q if field in ("fsf", "filtered") else a)[field].eq(2.0).all(),
                f"Review sampling interval: {field}",
            )
        check(q.correct_length.all(), "FEAT length mismatch")
        fields = [
            "scanner",
            "end",
            "json",
            "image",
            "fsf",
            "filtered",
            "sar",
            "sar_end",
            "angle",
            "duration",
            "effective",
            "critical",
            "aspect",
        ]
        z = (
            a[fields]
            .agg(["count", "min", "median", "max"])
            .T.rename_axis("field")
            .reset_index()
        )
        put("protocol", z)
    print(z.to_string(index=False))


if __name__ == "__main__":
    main()
