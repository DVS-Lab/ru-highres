"""Check high-resolution task EVs and relative scanner clocks for unmatched pairs."""

import os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.io import loadmat
from prepare import js
from source_audit import files, header
from study import roots
from feedback import check


def relative_start(mat):
    tm = datetime.strptime(
        mat["__header__"].decode().split("Created on:")[-1].strip(),
        "%a %b %d %H:%M:%S %Y",
    )
    return (tm - datetime(1970, 1, 1)).total_seconds() - mat["run_time"]


def scan_clock(ds):
    time = str(ds.AcquisitionTime)
    return (
        int(time[:2]) * 3600
        + int(time[2:4]) * 60
        + float(time[4:])
        - (ds.InstanceNumber - 1) * float(ds.RepetitionTime) / 1000
    )


def main():
    o, w, g, h = roots()
    beh = Path(os.environ["BEHAV"])
    t = Path(os.environ["T"])
    rows = []
    for s in js(g / "unmatched.json"):
        n = s[4:]
        folder = beh / n
        root = t / (os.environ["RU_DICOM_PREFIX"] + n)
        scans = []
        for f in root.glob("*/*"):
            if (
                not f.is_dir()
                or "bold" not in f.name.lower()
                or "registration" in f.name.lower()
            ):
                continue
            paths = files(f)
            ds = header(paths[0])
            scans.append((int(ds.SeriesNumber), scan_clock(ds), len(paths)))
        scans.sort()
        times = sorted(
            relative_start(loadmat(v, simplify_cells=True))
            for v in folder.glob(n + "_*feedback_*.mat")
        )
        check(len(times) == 4 and len(scans) >= 4, "Unexpected main schedule")
        for (_, st, _), mt in zip(scans[:4], times, strict=True):
            check(abs((st - scans[0][1]) - (mt - times[0])) < 5, "Main clocks")
        previous = None
        for i in [1, 2]:
            mat = loadmat(folder / f"{n}_GuessingGame{i}.mat", simplify_cells=True)
            run = pd.DataFrame(mat["data"])
            ev = beh / "EV_files_GuessingGame" / n / f"run{i}"
            if ev.is_dir():
                for label, c in [
                    ("gain", 3),
                    ("loss", 1),
                    ("neutral", 2),
                    ("choice", 0),
                    ("lapse", -1),
                ]:
                    a = np.loadtxt(ev / (label + ".txt"), ndmin=2)
                    sel = (
                        run[(run.lapse == 0) & (run.outcome == c)]
                        if c > 0
                        else run[run.lapse == int(c < 0)]
                    )
                    np.testing.assert_allclose(
                        a[:, 0],
                        sel["feedback_onset" if c > 0 else "decisionphase_onset"],
                        rtol=0,
                        atol=1e-4,
                    )
            diff = relative_start(mat) - times[0]
            dup = (
                0
                if previous is None
                else (run.eq(previous) | (run.isna() & previous.isna()))
                .all(axis=1)
                .sum()
            )
            previous = run
            row = dict(
                subject=s,
                run=i,
                ev=ev.is_dir(),
                elapsed=diff,
                runtime=mat["run_time"],
                duplicates=dup,
            )
            if len(scans) > 3 + i:
                num, start, frames = scans[3 + i]
                row.update(
                    series=num, frames=frames, clock_error=start - scans[0][1] - diff
                )
            rows.append(row)
    z = pd.DataFrame(rows)
    z.to_csv(o / "recovery.tsv", sep="\t", index=False)
    print(z.drop(columns=["subject"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
