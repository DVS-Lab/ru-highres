"""Exploratory sensitivity of posterior minus anterior mean feedback slopes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from deck_data import jackknife
from feedback import check
from manuscript_stats import tsv, interval
from prepare import js
from quiz_group import flips, model_gain
from quiz_outcomes import ICT, ROIS, RUNS, FULL, SUBSETS, labels, project, unit


def one(job):
    folder, values = job
    by_run = []
    grams = []
    with np.load(folder / "regions.npz") as m:
        for j in RUNS:
            d = tsv(folder / f"{ICT}_{j}.tsv")
            v = values[values.run == j]
            np.testing.assert_array_equal(d.trial, v.trial)
            targets, _ = labels(d, v)
            q = targets["Q"][1]
            signal = np.load(folder / f"{ICT}_{j}_24.npy", mmap_mode="r")
            x = np.stack([signal[:, m[key]].mean(1) for key in ROIS], axis=1)
            raw = v.Q.to_numpy()
            cols = v[list(FULL)].to_numpy()
            z = q @ cols
            norms = np.linalg.norm(z, axis=0)
            design = np.divide(z, norms, out=np.zeros_like(z), where=norms > 1e-8)
            g = np.column_stack([design, unit(q @ (x[:, 3] - x[:, 2]))])
            grams.append(g.T @ g)
            rows = {}
            for key in ["Q", "Q_core", "Q_net", "Q_history", "Q_cells", "Q_value"]:
                p = targets[key][1]
                rows[key] = p
            for key in ["E", "novel", "recent", "K"]:
                rows["net_" + key] = project(q, v[["S", "U", "P", key]].to_numpy())
            rows["net_familiar"] = project(
                q, v[["S", "U", "P", "novel", "recent"]].to_numpy()
            )
            for key, p in rows.items():
                r = p @ raw
                partial = p @ x
                # Percent-of-mean FILM beta per one original within-run SD of Q.
                slope = raw.std(ddof=1) * (r @ x) / (r @ r)
                corr = unit(r) @ partial / np.linalg.norm(partial, axis=0)
                contrast = unit(r) @ unit(partial[:, 3] - partial[:, 2])
                by_run.append(
                    dict(
                        run=j,
                        term=key,
                        correlation=corr[3] - corr[2],
                        difference_signal=contrast,
                        scaled=slope[3] - slope[2],
                        posterior=slope[3],
                        anterior=slope[2],
                        remaining=(r @ r) / np.sum((q @ raw) ** 2),
                    )
                )
    return pd.DataFrame(by_run).assign(subject=folder.name), np.mean(grams, axis=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--estimates", type=Path, required=True)
    args = cli.parse_args()
    os.umask(0o077)
    people = js(args.cache / "groups.json")["screen19"]
    root = args.estimates
    v = tsv(root / "trials.tsv")
    check(set(v.subject) == set(people) and len(people) == 19, "Roster")
    with ProcessPoolExecutor(8) as pool:
        frames, g = zip(
            *pool.map(
                one, [(args.cache / "cache" / s, v[v.subject == s]) for s in people]
            ),
            strict=True,
        )
    a = pd.concat(frames, ignore_index=True)
    ref = (
        tsv(root / "aggregate/estimates.tsv")
        .query("roi=='AH-PH' and readout=='mean'")
        .set_index("term")
    )
    rows = []
    for term, t in a.groupby("term"):
        for metric in [
            "scaled",
            "anterior",
            "posterior",
            "difference_signal",
            "correlation",
        ]:
            u = t.pivot(index="subject", columns="run", values=metric)
            z = u.mean(axis=1).to_numpy()
            check(len(z) == 19 and not u.isna().any().any(), "Missing slope")
            if metric == "correlation" and term in ref.index:
                np.testing.assert_allclose(z.mean(), -ref.at[term, "mean"], atol=1e-8)
            deleted = (z.sum() - z) / (len(z) - 1)
            rows.append(
                dict(
                    term=term,
                    metric=metric,
                    **interval(z),
                    first=u[1].mean(),
                    second=u[2].mean(),
                    change_p=interval(u[2] - u[1])["p"],
                    left=t.remaining.mean(),
                    delete_min=deleted.min(),
                    delete_max=deleted.max(),
                )
            )
    table = pd.DataFrame(rows)
    samples = np.stack(
        [
            a[a.term == row.term].groupby("subject")[row.metric].mean().to_numpy()
            for row in table.itertuples()
        ],
        axis=1,
    )
    table["exact"] = flips(samples[:, None, :])[0][0]
    for label, cols in SUBSETS.items():
        grams = np.stack(g)
        added = model_gain(grams, cols) - model_gain(
            grams, [c for c in cols if c != "Q"]
        )
        table = pd.concat(
            [
                table,
                pd.DataFrame(
                    [dict(term=label, metric="increment", **jackknife(added))]
                ),
            ],
            ignore_index=True,
        )
    table.to_csv(root / "aggregate/gradient.tsv", sep="\t", index=False, mode="x")
    a.to_csv(root / "gradient.tsv", sep="\t", index=False, mode="x")
    print("Verified paired hippocampal mean signals for", len(people), "participants.")


if __name__ == "__main__":
    main()
