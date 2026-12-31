"""Decompose changes in PH minus AH correlations and vary their spatial support."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import check
from manuscript_stats import interval, tsv
from prepare import js
from quiz_group import flips
from quiz_outcomes import ICT, RUNS, labels, project, unit
from spatial_pooling import OFFSETS, WIDTHS, pooling

HISTORY = ("K", "E", "novel", "recent")
ALL = (1 << len(HISTORY)) - 1
TERMS = {0: "Q_net", ALL: "Q_history", -1: "Q", -2: "Q_core"}


def contributions(scores):
    """Marginal changes averaged over all orders, participant by participant."""
    check(scores.shape[-1] == ALL + 1, "Missing subsets")
    changes = []
    for order in permutations(range(len(HISTORY))):
        row = np.empty((*scores.shape[:-1], len(HISTORY)))
        have = 0
        for j in order:
            new = have | (1 << j)
            row[..., j] = scores[..., new] - scores[..., have]
            have = new
        changes.append(row)
    out = np.mean(changes, axis=0)
    np.testing.assert_allclose(
        out.sum(-1), scores[..., ALL] - scores[..., 0], atol=1e-12
    )
    return out


def weights(xyz, posterior):
    """Pool each region's averaging weights, equivalent to pooling each trial."""
    indicators = np.stack([~posterior, posterior]).astype(float)
    native = indicators / indicators.sum(1, keepdims=True)
    yield 0, native, np.zeros(2)
    for width in WIDTHS:
        for offset in OFFSETS:
            w = pooling(xyz, width, offset)(native)
            np.testing.assert_allclose(w.sum(1), 1)
            cross = (w * indicators[::-1]).sum(1)
            yield width, w, cross


def measurements(q, raw, x):
    r = q @ raw
    z = q @ x
    a, p = unit(r) @ z / np.linalg.norm(z, axis=0)
    slope = raw.std(ddof=1) * (r @ (x[:, 1] - x[:, 0])) / (r @ r)
    return dict(correlation=p - a, anterior=a, posterior=p, scaled=slope)


def participant(job):
    folder, values = job
    out = []
    with np.load(folder / "regions.npz") as data:
        a, p = data["anterior"], data["posterior"]
        check(a.any() and p.any() and not (a & p).any(), "Ambiguous masks")
        keep = a | p
        params = list(weights(data["xyz"][keep], p[keep]))
    for run in RUNS:
        d = tsv(folder / f"{ICT}_{run}.tsv")
        v = values[values.run == run]
        np.testing.assert_array_equal(d.trial, v.trial)
        target, _ = labels(d, v)
        base = target["Q"][1]
        raw = v.Q.to_numpy()
        total = np.sum((base @ raw) ** 2)
        maps = np.load(folder / f"{ICT}_{run}_24.npy", mmap_mode="r")[:, keep]
        check(len(maps) == len(d) and np.isfinite(maps).all(), "Map support")
        models = {i: target[k][1] for i, k in TERMS.items()}
        for i in range(1, ALL):
            cols = ["S", "U", "P"] + [k for j, k in enumerate(HISTORY) if i & (1 << j)]
            models[i] = project(base, v[cols].to_numpy())
        for width, w, cross in params:
            x = maps @ w.T
            for i, q in models.items():
                if width and i not in TERMS:
                    continue
                out.append(
                    dict(
                        subject=folder.name,
                        run=run,
                        subset=i,
                        width=width,
                        AH_from_PH=cross[0],
                        PH_from_AH=cross[1],
                        remaining=np.sum((q @ raw) ** 2) / total,
                        df=np.trace(q),
                        **measurements(q, raw, x),
                    )
                )
    return (
        pd.DataFrame(out)
        .groupby(["subject", "run", "subset", "width"], as_index=False)
        .mean()
    )


def history(frame):
    native = frame[(frame.width == 0) & (frame.subset >= 0)]
    rows = []
    for i, g in native.groupby("subset"):
        run = g.pivot(index="subject", columns="run", values="correlation")
        terms = "+".join(k for j, k in enumerate(HISTORY) if i & (1 << j))
        z = g.groupby("subject").mean(numeric_only=True)
        rows.append(
            dict(
                subset=i,
                controls=terms or "none",
                remaining=z.remaining.mean(),
                df=z.df.mean(),
                anterior=z.anterior.mean(),
                posterior=z.posterior.mean(),
                first=run[1].mean(),
                second=run[2].mean(),
                run_r=run[1].corr(run[2]),
                **interval(z.correlation),
            )
        )
    effects = {}
    for metric in ("correlation", "anterior", "posterior", "scaled", "remaining"):
        w = native.groupby(["subject", "subset"])[metric].mean().unstack()
        scores = w.loc[:, range(ALL + 1)].to_numpy()
        changes = contributions(scores)
        effects[metric, "all", "full"] = scores[:, ALL] - scores[:, 0]
        for j, name in enumerate(HISTORY):
            bit = 1 << j
            effects[metric, name, "first"] = scores[:, bit] - scores[:, 0]
            effects[metric, name, "last"] = scores[:, ALL] - scores[:, ALL - bit]
            effects[metric, name, "average"] = changes[:, j]
    exact = flips(np.stack(list(effects.values()), axis=1)[:, None, :])[0][0]
    diff = [
        dict(metric=k, control=c, entry=e, exact=p, **interval(x))
        for ((k, c, e), x), p in zip(effects.items(), exact, strict=True)
    ]
    return pd.DataFrame(rows), pd.DataFrame(diff)


def spatial(frame):
    rows = []
    for i, term in TERMS.items():
        g = (
            frame[frame.subset == i]
            .groupby(["subject", "width"])
            .mean(numeric_only=True)
        )
        for metric in ["correlation", "scaled"]:
            wide = g[metric].unstack()
            for w in [0, *WIDTHS]:
                sub = g.xs(w, level="width")
                rows.append(
                    dict(
                        term=term,
                        metric=metric,
                        width=w,
                        AH_from_PH=sub.AH_from_PH.mean(),
                        PH_from_AH=sub.PH_from_AH.mean(),
                        **interval(wide[w]),
                    )
                )
                if w:
                    rows.append(
                        dict(
                            term=term,
                            metric=metric,
                            width=-w,
                            **interval(wide[0] - wide[w]),
                        )
                    )
    return pd.DataFrame(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("estimates", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    people = js(args.cache / "groups.json")["screen19"]
    v = tsv(args.estimates / "trials.tsv")
    check(len(people) == 19 and set(people) == set(v.subject), "Roster mismatch")
    jobs = [(args.cache / "cache" / s, v[v.subject == s]) for s in people]
    with ProcessPoolExecutor(10) as pool:
        frame = pd.concat(pool.map(participant, jobs), ignore_index=True)
    check(
        len(frame) == 19 * 2 * (16 + 2 + 8) and not frame.isna().any().any(),
        "Missing values",
    )
    prev = tsv(args.estimates / "gradient.tsv")
    terms = (
        TERMS
        | {1 << j: "net_" + k for j, k in enumerate(HISTORY)}
        | {12: "net_familiar"}
    )
    native = frame[(frame.width == 0) & frame.subset.isin(terms)].copy()
    native["term"] = native.subset.map(terms)
    for table in [native, prev]:
        table.set_index(["subject", "run", "term"], inplace=True, verify_integrity=True)
        table.sort_index(inplace=True)
    ref = prev[prev.index.get_level_values("term").isin(terms.values())]
    check(ref.index.equals(native.index), "Incorrect comparison")
    cols = ["correlation", "scaled", "remaining"]
    np.testing.assert_allclose(native[cols], ref[cols], atol=1e-7)
    models, diff = history(frame)
    args.out.mkdir()
    for name, table in [
        ("participants", frame),
        ("models", models),
        ("changes", diff),
        ("boundary", spatial(frame)),
    ]:
        table.to_csv(args.out / (name + ".tsv"), sep="\t", index=False, mode="x")
    print("Verified", len(ref), "run/model rows for", len(people), "participants.")


if __name__ == "__main__":
    main()
