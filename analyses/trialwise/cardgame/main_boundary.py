"""Test persistence of cross-task transfer after deleting switch-adjacent trials."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from feedback import check
from main_context import original, assemble, read_scores, mean_person, stratify, balance
from source_order import order_test
from study import put, infer
from transfer import KEYS, centered, targets_for, folds
from manuscript_stats import tsv


def retained(d, method, rng):
    check(
        d.trial.is_monotonic_increasing and d.trial.is_unique and d.scan.nunique() == 1,
        "Trial order",
    )
    ix = np.arange(len(d))
    if method == "base":
        return ix
    if method == "lowfd":
        return ix[d.fd <= 0.5]
    kind, num = method.split("_")
    check(kind in ("start", "later", "allstart", "alllater"), "Unknown boundary")
    if not kind.startswith("all") and d.scan.iloc[0] == 1:
        return ix
    n = int((d.trial <= int(num)).sum())
    if kind.endswith("start"):
        return ix[n:]
    # Removing the final trials can make the adjusted target unidentified.
    after = ix[d.trial > int(num)]
    check(len(after) >= n, "Insufficient comparison trials")
    return np.delete(ix, rng.choice(after, n, replace=False))


def draw(trials, method, rng):
    indices = {}
    labs = {}
    redraws = 0
    for k, d in trials.items():
        for _ in range(100):
            j = retained(d, method, rng)
            try:
                labs[k] = targets_for(d.iloc[j].reset_index(drop=True), k[0])[0]
                indices[k] = j
                break
            except ValueError as exc:
                if "later" not in method or str(exc) not in (
                    "Insufficient residual target variation",
                    "Unidentified direction",
                ):
                    raise
                redraws += 1
        else:
            raise ValueError("No identifiable matching subset")
    return indices, labs, redraws


def refit(job):
    s, methods, index = job
    f = Path(os.environ["W"]) / "cache" / s
    grid = np.load(f / "regions.npz")
    trials = {k: tsv(f / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    maps = {k: np.load(f / f"{k[0]}_{k[1]}_24.npy", mmap_mode="r") for k in KEYS}
    rows = []
    for m, method in enumerate(methods):
        rng = np.random.default_rng([261231, index, m])
        reps = 64 if "later" in method else 1
        scores = {"ventral": [], "anterior": []}
        count = 0
        for _ in range(reps):
            indices, labs, redraws = draw(trials, method, rng)
            count += redraws
            for roi in scores:
                x = {
                    k: centered(maps[k][j][:, grid[roi]])[None]
                    for k, j in indices.items()
                }
                scores[roi].append(folds(x, labs)[0])
        for roi in ["ventral", "anterior"]:
            z = np.mean(scores[roi], axis=0)
            for (source, i, j), r in zip(
                product(["ACT", "ICT"], [1, 2], [1, 2]), z, strict=True
            ):
                rows.append(
                    dict(
                        subject=s,
                        method=method,
                        roi=roi,
                        source=source,
                        i=i,
                        j=j,
                        P=r[0],
                        U=r[1],
                        P_net=r[4],
                        U_net=r[5],
                        P_strict=r[6],
                        U_strict=r[7],
                        used=sum(len(ix) for ix in indices.values()),
                        redraws=count,
                    )
                )
    return rows


def main():
    mode = sys.argv[1]
    methods = {
        "switch": ["start_5", "later_5", "start_10", "later_10"],
        "allruns": ["allstart_5", "alllater_5", "allstart_10", "alllater_10"],
        "targets": ["base", "lowfd"],
    }[mode]
    w, _, first = original()
    q = read_scores(w, first)
    out = Path(os.environ["O"]) / f"{mode}_folds.tsv"
    if "--resume" in sys.argv and out.is_file():
        d = tsv(out)
        check(set(d.method) == set(methods), "Unexpected methods")
    else:
        with ProcessPoolExecutor(5) as pool:
            d = pd.DataFrame(
                sum(
                    pool.map(
                        refit, [(s, methods, i) for i, s in enumerate(first.index)]
                    ),
                    [],
                )
            )
        d.to_csv(out, index=False, sep="\t", mode="x")
    baseline = mean_person(q, first)
    if mode == "targets":
        actual = assemble(d[d.method == "base"], first)
        key = ["subject", "source", "i", "j"]
        cols = ["VS_P", "VS_U", "AH_P", "AH_U"]
        np.testing.assert_allclose(
            actual.set_index(key).sort_index()[cols],
            q.set_index(key).sort_index()[cols],
            atol=1e-8,
        )
        print("Original folds verified", len(actual), flush=True)
    tables = {}
    counts = {}
    for name, v in d.groupby("method"):
        counts[name] = v.groupby("subject").used.first().loc[first.index]
        tables[name] = assemble(v, first)
        if name == "base":
            for tag in ["net", "strict"]:
                tables[tag] = assemble(
                    v.assign(P=v["P_" + tag], U=v["U_" + tag]), first
                )
                counts[tag] = counts[name]
    rows = []
    deltas = []
    for name, z in tables.items():
        summary = mean_person(z, first)
        for row in stratify(summary, first, name):
            keep = {
                "all": np.ones(len(first), bool),
                "ACT_first": first,
                "ICT_first": ~first,
            }[row["group"]]
            rows.append(dict(row, outcomes=counts[name][keep].sum()))
        if name != "base":
            ref = "base"
            if "start" in name:
                ref = name.replace("start", "later")
            b = baseline if ref == "base" else mean_person(tables[ref], first)
            deltas.append(dict(method=name, comparator=ref, **infer(summary.D - b.D)))
            if ref != "base":
                deltas.append(
                    dict(
                        method=name, comparator="base", **infer(summary.D - baseline.D)
                    )
                )
    put("sensitivity_" + mode, rows)
    put("deltas_" + mode, deltas)
    put(
        "moderation_" + mode,
        [
            dict(
                method=k,
                **order_test(mean_person(v, first).D, first),
                **balance(mean_person(v, first).D, first),
            )
            for k, v in tables.items()
        ],
    )
    print("Completed", mode, len(d), flush=True)


if __name__ == "__main__":
    main()
