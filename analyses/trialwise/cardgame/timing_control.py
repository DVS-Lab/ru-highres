"""Outcome-blind visual timing check. Do not choose alignments from fitted effects."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import nibabel as nib
from archived_design import vest
from manuscript_stats import tsv
from prepare import js
from pilot import responses
from feedback import check


def design(d, times):
    q = d.dropna(subset=["outcome"])
    a = responses(times, d.choice_onset, d.choice_duration).sum(1)
    b = responses(times, q.onset, q.duration).sum(1)
    return np.column_stack([a, b])


def fit_score(p, y, x):
    z = p @ x
    fit = z @ np.linalg.lstsq(z, y, rcond=None)[0]
    return 100 * np.sum(fit**2) / (y @ y)


def main():
    o, g, w, prev = [Path(os.environ[k]) for k in ["O", "G", "W", "PREV"]]
    solo = os.environ["SUB"]
    clocks = tsv(o / "clock.tsv")
    keys = [(s, i) for s in js(prev / "eligible.json") for i in [1, 2]] + [(solo, 1)]
    labels = {
        k: tsv((o if k[0] == solo else g) / "labels" / f"{k[0]}_{k[1]}.tsv")
        for k in keys
    }
    estimates = []
    for s, i in keys:
        d = labels[s, i]
        grid = np.load(w / "cache" / s / "regions.npz")
        if s == solo:
            run = o / "film24" / s / "card_1.feat"
            obj = nib.load(run / "filtered_func_data.nii.gz")
            ij = np.rint(grid["xyz"][grid["V1V2"]] / obj.header.get_zooms()[:3]).astype(
                int
            )
            a = obj.get_fdata(dtype=np.float32)[tuple(ij.T)].T
            a = a[:, a.mean(0) > 0]
            y = ((a - a.mean(0)) * 100 / a.mean(0)).mean(1)
            x = vest(run / "design.mat")
            start = js(o / "jobs" / s / "checks.json")["stc"]
        else:
            with np.load(prev / "people" / s / f"card_{i}.npz") as a:
                y = a["y"][:, grid["V1V2"][a["shared"]]].mean(1)
                x = a["x"]
                start = float(a["start"])
        first = d.outcome.count() + 1 + int(d.outcome.isna().any())
        nuisance = np.column_stack([np.ones(len(y)), x[:, first:]])
        p = np.eye(len(y)) - nuisance @ np.linalg.pinv(nuisance)
        y = p @ y
        rec = dict(subject=s, run=i)
        tr = clocks.loc[(clocks.subject == int(s[4:])) & (clocks.run == i), "tr"].item()
        check(abs(tr - 2) < 0.02, "Clock scale")
        for label, step in [("nominal", 2), ("acquired", tr)]:
            times = np.arange(len(y)) * step + start
            score = fit_score(p, y, design(d, times))
            # Exclude both runs from the same participant and closely matching schedules.
            alt = [
                fit_score(p, y, design(other, times))
                for (sub, _), other in labels.items()
                if sub != s
                and np.median(abs(other.choice_onset.values - d.choice_onset.values))
                > 1
            ]
            rec.update(
                {
                    label: score,
                    label + "_other": np.median(alt),
                    label + "_rank": np.mean(np.asarray(alt) < score),
                }
            )
        estimates.append(rec)
    z = pd.DataFrame(estimates)
    z.to_csv(o / "visual.tsv", sep="\t", index=False)
    print(z[z.subject == solo].drop(columns="subject").round(3).to_string(index=False))
    print(z[z.subject != solo].groupby("subject").mean().mean().round(3))


if __name__ == "__main__":
    main()
