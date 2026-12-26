"""Common inputs and within-person group inference for the three-outcome extension."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from cohorts import exact, groups
from manuscript_stats import tsv, interval, holm
from study import roots

OUT, W, G, H = (
    roots()
    if "O" in os.environ and all(k in os.environ for k in ("W", "G", "H"))
    else (None,) * 4
)
CARD, PRIOR, MONEY, BEHAV = (
    Path(os.environ.get(k, ".")) for k in ("CARD", "PRIOR", "MONEY", "BEHAV")
)
SEED = 261226


def save(name, records):
    pd.DataFrame(records).to_csv(OUT / (name + ".tsv"), sep="\t", index=False, mode="x")


def monetary_rows(s, i):
    return tsv(G / "film24" / s / f"card_{i}.feat/trials.tsv")


def estimate(values, ref=0):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return dict(
            n=len(x), mean=x.mean() if len(x) else np.nan, reason="insufficient pairs"
        )
    if np.ptp(x) < 1e-13:
        return dict(n=len(x), mean=x.mean(), above=sum(x > ref), reason="constant")
    loo = (sum(x) - x) / (len(x) - 1)
    return dict(
        **interval(x, ref), exact=exact(x - ref), loo_min=loo.min(), loo_max=loo.max()
    )


def adjust_family(frame, mask, label, field="exact"):
    x = frame.loc[mask, field]
    if not len(x):
        raise ValueError("empty family")
    frame.loc[mask, "family"] = label
    frame.loc[mask, "holm"] = np.where(x.isna(), np.nan, holm(x.fillna(1).to_numpy()))


def slopes(sample="paired"):
    d = tsv(PRIOR / "slopes.tsv")
    return d[
        (d.spec == "adjusted") & (d.roi == "ventral") & d.subject.isin(groups()[sample])
    ]
