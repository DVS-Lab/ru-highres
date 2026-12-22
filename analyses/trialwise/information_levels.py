"""Compare frequency, surprise and belief revision without selecting a neural result."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from archive_bins import programmed
from bonus_value import bonus_values
from feedback import check, trials

METRICS = [
    "programmed",
    "legacy_level",
    "p_prior",
    "surprise_bits",
    "shift_pp",
    "change_pp",
    "update_bits",
    "exposure",
]


def add_frequency(rows):
    return rows.assign(programmed=[programmed(t.deck, t.outcome) / 10 for t in rows.itertuples()])


def summary(rows):
    per_run = []
    by_level = []
    for (sub, run), r in rows.groupby(["subject", "run"]):
        for i, left in enumerate(METRICS):
            for right in METRICS[i + 1 :]:
                per_run.append(
                    dict(
                        subject=sub,
                        run=run,
                        left=left,
                        right=right,
                        rho=spearmanr(r[left], r[right]).statistic,
                    )
                )
        for name in ("programmed", "legacy_level"):
            for level in (1, 2, 3, 4):
                selected = r[r[name] == (level / 10 if name == "programmed" else level)]
                by_level.append(
                    dict(
                        subject=sub,
                        run=run,
                        scheme=name,
                        level=level,
                        n=len(selected),
                        **selected[METRICS].mean().to_dict(),
                    )
                )
    return pd.DataFrame(per_run), pd.DataFrame(by_level)


def audit(project, out):
    folders = sorted((project / "derivatives/fsl").glob("sub-*"))
    check(len(folders) == 19, "Check cohort")
    tables = []
    for folder in folders:
        t = trials(project / "EVfiles" / folder.name, "informative", archive=True)
        hits = t[t.outcome.notna()].reset_index(drop=True)
        check(
            hits[["run", "trial"]].equals(hits.sort_values(["run", "trial"])[["run", "trial"]]),
            "Out of order",
        )
        tables.append(add_frequency(hits.join(bonus_values(hits))).assign(subject=folder.name))
    rows = pd.concat(tables, ignore_index=True)
    check(np.isfinite(rows[METRICS]).all().all(), "Invalid behavioral targets")
    correlations, levels = summary(rows)
    by_person = correlations.groupby(["left", "right", "subject"]).rho.mean()
    out.mkdir(mode=0o700)
    by_person.groupby(["left", "right"]).agg(["count", "mean", "median", "min", "max"]).to_csv(
        out / "correlations.tsv", sep="\t"
    )
    levels.to_csv(out / "counts.tsv", index=False, sep="\t")
    rows[["subject", "run", "trial", *METRICS]].to_csv(out / "trials.tsv", index=False, sep="\t")
    for scheme, d in levels.groupby("scheme"):
        print(scheme, d.groupby("level").n.agg(["min", "median", "max", "sum"]))
        print(
            d.groupby(["subject", "level"])[METRICS]
            .mean()
            .groupby("level")
            .mean()
            .round(4)
            .to_string()
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    audit(**vars(parser.parse_args()))
