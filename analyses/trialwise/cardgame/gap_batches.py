"""Compare DICOM content batch boundaries with acquisition-clock slopes."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
import pandas as pd
import pydicom
from gap_stage import paths
from source_audit import files
from study import put


def seconds(x):
    return int(x[:2]) * 3600 + int(x[2:4]) * 60 + float(x[4:])


def batches(ix, t):
    # Exclude partial first and last writes. Discard irregular groups rather
    # than assuming uninterrupted acquisition based on directory positions.
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(t) > 1)]
    a, b = starts[1:-2], starts[2:-1]
    size = ix[b] - ix[a]
    dt = (t[b] - t[a]) / size
    return size, dt


def person(s):
    root = Path(os.environ["T2"]) / (os.environ["RU_DICOM_PREFIX"] + s[4:])
    dirs = sorted(
        [
            p
            for p in root.glob("*/*")
            if p.is_dir()
            and "bold" in p.name.lower()
            and "registration" not in p.name.lower()
        ],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    rows = []
    for i, path in enumerate(dirs):
        d = [
            pydicom.dcmread(
                p,
                stop_before_pixels=True,
                specific_tags=["ContentTime", "AcquisitionTime", "InstanceNumber"],
            )
            for p in files(path)
        ]
        ix = np.array([int(x.InstanceNumber) for x in d])
        content = np.array([seconds(x.ContentTime) for x in d])
        acq = np.array([seconds(x.AcquisitionTime) for x in d])
        n, dt = batches(ix, content)
        valid = np.isin(n, [10, 20])
        regular = dt[valid]
        rows.append(
            dict(
                subject=s,
                scan=i + 1,
                complete=len(ix) == ix[-1],
                n=len(dt),
                regular=len(regular),
                other=sum(~valid),
                batch=np.median(regular) if len(regular) else np.nan,
                acq=np.polyfit(ix, acq, 1)[0],
                max_residual=max(
                    abs(acq - acq[0] - (ix - ix[0]) * np.polyfit(ix, acq, 1)[0])
                ),
                within_5ms=int(sum(abs(regular - 2) < 0.005)),
            )
        )
    return rows


if __name__ == "__main__":
    o, *_ = paths()
    with ProcessPoolExecutor(3) as pool:
        d = pd.DataFrame(
            sum(
                pool.map(
                    person, pd.read_csv(o / "clocks.tsv", sep="\t").subject.unique()
                ),
                [],
            )
        )
    d.to_csv(o / "batches.tsv", sep="\t", index=False)
    rows = []
    for key, z in d.groupby("complete"):
        rows.append(
            dict(
                complete=key,
                runs=len(z),
                runs_with_regular=z.batch.count(),
                groups=z.n.sum(),
                regular=z.regular.sum(),
                within=z.within_5ms.sum(),
                median_batch=z.batch.median(),
                min_batch=z.batch.min(),
                max_batch=z.batch.max(),
                median_acq=z.acq.median(),
                worst_residual=z.max_residual.max(),
            )
        )
    put("batch_clock", rows)
    print(rows)
