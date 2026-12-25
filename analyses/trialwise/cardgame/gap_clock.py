"""Clock audit independent of gain/loss, ROI transfer and task-derived effects."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
import pydicom
from nibabel.nicom.csareader import get_csa_header
import nibabel as nib
from source_audit import files
from gap_stage import paths
from manuscript_stats import tsv
from prepare import js
from feedback import check
from audit_missing import scan_clock
from pilot import responses
from archived_design import vest
from study import infer, put


def clock(folder):
    ff = files(folder)
    selected = sorted(set([0, 1, len(ff) // 2, len(ff) - 1]))
    d = [pydicom.dcmread(ff[k], stop_before_pixels=True) for k in selected]
    n = np.array([int(x.InstanceNumber) - 1 for x in d])
    t = np.array([scan_clock(x) + 2 * (1 + i) for x, i in zip(d, n)])
    dt = np.polyfit(n, t, 1)[0]
    resid = t - t[0] - n * dt
    protocol = get_csa_header(d[0], "series")["tags"]["MrPhoenixProtocol"]["items"][0]

    def val(key):
        return int(re.search(re.escape(key) + r"\s*=\s*(\d+)", protocol)[1])

    total = val("lTotalScanTimeSec")
    nominal = val("alTR[0]") / 1e6
    m = val("lRepetitions") + 1
    check(
        d[0].RepetitionTime == 2000
        and nominal == 2
        and n[0] == 0
        and m - 3 <= n[-1] < m,
        "Scanner schedule",
    )
    slices = [
        np.sort(get_csa_header(x, "image")["tags"]["MosaicRefAcqTimes"]["items"])
        for x in d
    ]
    period = np.mean([np.polyfit(np.arange(30), arr, 1)[0] * 0.03 for arr in slices])
    return dict(
        dt=dt,
        nominal=nominal,
        protocol_frames=m,
        total=total,
        observed=len(ff),
        end_missing=int(m - 1 - n[-1]),
        extra=total - m * 2,
        drift=(m - 1) * (dt - 2),
        nonlinear=max(abs(resid)),
        slice_cycle=period,
    )


def predict_late(y, x, t, rows, step):
    # Transfer only coefficients learned early. Remove nuisance separately in
    # each test segment; no behavioral effect or sign is used for timing.
    t = t + step * np.arange(len(y))
    a = responses(t, rows.choice_onset, rows.choice_duration).sum(1)
    b = responses(t, rows.onset, rows.duration).sum(1)
    cols = []
    for vec, at, dur in [
        (a, rows.choice_onset, rows.choice_duration),
        (b, rows.onset, rows.duration),
    ]:
        deriv = (
            responses(t + 0.1, at, dur).sum(1) - responses(t - 0.1, at, dur).sum(1)
        ) / 0.2
        cols.extend([vec, deriv])
    z = np.column_stack(cols)

    def split(j):
        k = np.column_stack([np.ones(len(j)), x[j]])
        u = np.column_stack([y[j], z[j]])
        clean = u - k @ (np.linalg.pinv(k) @ u)
        return clean[:, 0], clean[:, 1:]

    cut = len(y) // 2
    train, zt = split(np.arange(0, cut - 5))
    test, zv = split(np.arange(cut + 5, len(y)))
    w = np.linalg.lstsq(zt, train, rcond=1e-10)[0]
    pred = zv @ w
    return np.corrcoef(pred, test)[0, 1], 1 - np.sum((pred - test) ** 2) / np.sum(
        test**2
    )


def person(s):
    o, prev, g, rec, w = paths()
    folder = Path(os.environ["T2"]) / (os.environ["RU_DICOM_PREFIX"] + s[4:])
    main = w / "cache" / s
    grid = np.load(main / "regions.npz")
    scans = sorted(
        [
            f
            for f in folder.glob("*/*")
            if f.is_dir()
            and "bold" in f.name.lower()
            and "registration" not in f.name.lower()
        ],
        key=lambda f: int(f.name.split("_")[-1]),
    )
    record = []
    for j, f in enumerate(scans):
        row = clock(f)
        row.update(subject=s, scan=j + 1)
        if j < 4:
            (entry,) = [a for a in js(main / "done.json") if int(a["scan"]) == j + 1]
            key = entry["key"]
            ev = tsv(main / (key + ".tsv"))
            raw = np.load(main / (key + "_fit.npz"))
            x, y, start = raw["x"], raw["y"][:, grid["V1V2"]].mean(1), entry["start"]
            miss = len(ev) < 40
            row["task"] = entry["task"]
        else:
            row["task"] = "card"
            i = j - 3
            if s == "sub-" + os.environ["MISSING_LABEL"]:
                record.append(row)
                continue
            ev = tsv(
                (rec if s == os.environ["SUB"] else g) / "labels" / f"{s}_{i}.tsv"
            ).dropna(subset=["outcome"])
            miss = len(ev) < 45
            if s == os.environ["SUB"]:
                run = rec / "film24" / s / "card_1.feat"
                image = nib.load(run / "filtered_func_data.nii.gz")
                ij = np.rint(
                    grid["xyz"][grid["V1V2"]] / image.header.get_zooms()[:3]
                ).astype(int)
                a = image.get_fdata(dtype=np.float32)[tuple(ij.T)].T
                a = a[:, a.mean(0) > 0]
                y = ((a - a.mean(0)) * 100 / a.mean(0)).mean(1)
                x = vest(run / "design.mat")
                start = js(rec / "jobs" / s / "checks.json")["stc"]
            else:
                raw = np.load(prev / "people" / s / f"card_{i}.npz")
                x, y, start = (
                    raw["x"],
                    raw["y"][:, grid["V1V2"][raw["shared"]]].mean(1),
                    float(raw["start"]),
                )
        check(len(y) in (272, 326), "Run lengths")
        nuisance = x[:, len(ev) + 1 + int(miss) :]
        for name, dt in [("nominal", 2), ("stamp", row["dt"])]:
            row["r_" + name], row["r2_" + name] = predict_late(
                y, nuisance, start, ev, dt
            )
        row["dr"] = row["r_stamp"] - row["r_nominal"]
        row["dr2"] = row["r2_stamp"] - row["r2_nominal"]
        record.append(row)
    return record


def main():
    o, _, _, _, w = paths()
    ids = js(w / "groups.json")["screen19"]
    with ProcessPoolExecutor(5) as pool:
        d = pd.DataFrame(sum(pool.map(person, ids), []))
    d.to_csv(o / "clocks.tsv", sep="\t", index=False)
    print(
        d.groupby("task")[["dt", "extra", "drift", "slice_cycle", "nonlinear", "dr"]]
        .agg(["min", "mean", "max", "count"])
        .round(6)
        .to_string()
    )
    rows = []
    for key, q in [("all", d), *list(d.groupby("task"))]:
        z = q.dropna(subset=["dr"]).groupby("subject").mean(numeric_only=True)
        for name in ("r_nominal", "r_stamp", "dr", "dr2"):
            rows.append(dict(task=key, metric=name, **infer(z[name])))
    put("clock_check", rows)
    print(
        pd.DataFrame(rows).query("metric=='dr'")[
            ["task", "n", "mean", "low", "high", "p"]
        ]
    )


if __name__ == "__main__":
    main()
