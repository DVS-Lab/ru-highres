"""Common inputs for the learning, timing and observer comparisons."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd
from scipy.stats import t

from archive_bins import programmed
from feedback import check
from manuscript_stats import interval, tsv
from meaning import labels, readout
from prepare import js
from transfer import KEYS, centered

RUNS = (1, 2)
DISTRIBUTION = np.array(
    [[programmed(d, letter) / 10 for letter in "DKXZ"] for d in (1, 2, 3)]
)


def inputs(folder, regions):
    events = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    for task, j in KEYS:
        frame = events[task, j]
        check(
            (frame.run == j).all() and (frame.trial.diff().dropna() > 0).all(),
            "Trial order",
        )
    labs = labels(events)[0]
    images = {r: {} for r in regions}
    with np.load(folder / "regions.npz") as masks:
        for k in KEYS:
            x = np.load(folder / f"{k[0]}_{k[1]}_24.npy")
            check(len(x) == len(events[k]), "Misaligned maps")
            for r in regions:
                images[r][k] = centered(x[:, masks[r]])[None]
    return events, labs, images


def response(images, labs, j):
    vs, ah = [readout(images[r], labs, j) for r in ("ventral", "anterior")]
    return {"VS": vs, "AH": ah, "difference": vs - ah}


def run_jobs(worker):
    root, out = (Path(os.environ[k]) for k in ("W", "OUT"))
    people = js(root / "groups.json")["screen19"]
    check(len(people) == len(set(people)) == 19, "Participant selection")
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(worker, [root / "cache" / s for s in people]))
    return out, results


def publish(out, name, rows):
    tab = pd.DataFrame(rows)
    check(
        len(tab) > 0 and not {"subject", "person", "folder"}.intersection(tab),
        "Invalid export",
    )
    tab.to_csv(out / f"export/{name}.tsv", sep="\t", index=False, mode="x")


def jackknife(estimates):
    """Rows: full cross-validation then deletion refits, one whole person omitted."""
    y = np.asarray(estimates)
    deleted = y[1:]
    n = len(deleted)
    se = deleted.std(axis=0, ddof=0) * np.sqrt(n - 1)
    check(np.isfinite(y).all() and np.all(se > 0), "Degenerate jackknife")
    width = t.ppf(0.975, n - 1) * se
    return dict(
        mean=y[0],
        low=y[0] - width,
        high=y[0] + width,
        se=se,
        p=2 * t.sf(abs(y[0] / se), n - 1),
        n=n,
        loo_min=deleted.min(),
        loo_max=deleted.max(),
    )


def changes(x, meta):
    check(x.ndim == 2 and x.shape[1] == 2, "Two runs required")
    for label, v in zip(
        ("early", "late", "change"), (x[:, 0], x[:, 1], x[:, 1] - x[:, 0]), strict=True
    ):
        yield dict(**meta, period=label, **interval(v))
