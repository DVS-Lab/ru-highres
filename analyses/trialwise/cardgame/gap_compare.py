"""Matched estimator and gap effects, equally weighted within person."""

import sys
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gap_stage import cohort, paths
from feedback import check
from prepare import js
from study import put, infer, KEYS, REGS
from transfer import centered
from decode_card import projection, ridge, auc, both, correlation
from guessing_transfer import training_target
from manuscript_stats import tsv


def corr(a, b):
    return np.sum(a * b, axis=-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def axis(x, y):
    return ridge(np.vstack([both(a) for a in x]), np.concatenate(y))


def compare(s, spatial, first_only=False, restricted=False, single_source=None):
    o, prev, g, rec, w = paths()
    target = cohort()[0]
    solo = os.environ["SUB"]
    runs = [1] if s == solo or first_only else [1, 2]
    root = rec if s == solo else g
    cache = w / "cache" / s
    grid = np.load(cache / "regions.npz")
    fold = o / ("restricted" if restricted else "estimates") / s
    labs = {}
    y = {}
    for i in runs:
        d = tsv(
            o / "jobs" / s / f"labels{i}.tsv"
            if s == target
            else root / "labels" / f"{s}_{i}.tsv"
        )
        labs[i] = d.dropna(subset=["outcome"]).reset_index(drop=True)
        y[i] = training_target(labs[i].query("outcome!=2"))[0].ravel()
    modes = []
    if s != target:
        modes = [
            "film",
            "full_nominal",
            "full_stamp",
            "gap1_nominal",
            "gap2_nominal",
            "gap1_stamp",
            "gap2_stamp",
        ]
    if spatial and s in cohort():
        modes += ["replay_nominal", "replay_stamp"]
    allmaps = {}
    masks = []
    for method in modes:
        for i in runs:
            with np.load(fold / f"{method}{i}.npz") as a:
                masks.append(a["ok"])
                allmaps[method, i] = a["maps"]
    common = np.logical_and.reduce(masks)
    if s != target:
        for clock in ["nominal", "stamp"]:
            for i in runs:
                allmaps["matched_" + clock, i] = allmaps[f"gap{i}_{clock}", i]
            modes.append("matched_" + clock)
    tests = {k: np.load(cache / f"{k[0]}_{k[1]}_24.npy") for k in KEYS}
    targets = {k: projection(tsv(cache / f"{k[0]}_{k[1]}.tsv"), k[0]) for k in KEYS}
    rows = []
    for roi in REGS:
        mask = grid[roi] & common
        check(mask.sum() > 20, "Sparse support")
        ref = "full_nominal" if s != target else "replay_nominal"
        for method in modes:
            x = {}
            comparisons = []
            for i in runs:
                ev = labs[i]
                keep = ev.outcome.values != 2
                a = allmaps[method, i][:, mask].astype(float)
                b = allmaps[ref, i][:, mask].astype(float)
                x[i] = centered(a[keep])
                base = centered(b[keep])
                u = axis([x[i]], [y[i]])
                v = axis([base], [y[i]])
                signed = ev.outcome.values[keep]
                amp = a[keep].mean(1)
                contrast = amp[signed == 3].mean() - amp[signed == 1].mean()
                comparisons.append(
                    [
                        np.mean(corr(centered(a), centered(b))),
                        corr(u - u.mean(), v - v.mean()),
                        contrast,
                        np.corrcoef(a.mean(1), b.mean(1))[0, 1],
                    ]
                )
            values = np.mean(comparisons, 0)
            scores = []
            for src in [[i] for i in runs] + ([runs] if len(runs) > 1 else []):
                beta = axis([x[i] for i in src], [y[i] for i in src])
                r = []
                for k in KEYS:
                    _, ys, p = targets[k]
                    r.append(
                        correlation(p, centered(tests[k][:, mask]) @ beta, ys[:, 0])
                    )
                if len(src) == 1 and len(runs) > 1:
                    other = 3 - src[0]
                    label = labs[other].query("outcome!=2").outcome.to_numpy()
                    acc = auc(label, x[other] @ beta)
                else:
                    acc = np.nan
                scores.append([np.mean(r[:2]), np.mean(r[2:]), acc])
            singles = np.mean(scores[: len(runs)], 0)
            a, u = scores[-1 if single_source is None else runs.index(single_source)][
                :2
            ]
            rows.append(
                dict(
                    subject=s,
                    roi=roi,
                    method=method,
                    support=mask.sum() / grid[roi].sum(),
                    voxels=mask.sum(),
                    pattern_r=values[0],
                    weight_r=values[1],
                    gain_loss=values[2],
                    mean_r=values[3],
                    auc=singles[2],
                    act=a,
                    ict=u,
                    transfer=a - u,
                    one_act=singles[0],
                    one_ict=singles[1],
                    one_transfer=singles[0] - singles[1],
                )
            )
    return rows


def summarize(d, tag):
    rows = []
    for roi, v in d.groupby("roi"):
        for method, g in v.groupby("method"):
            z = g.set_index("subject")
            ref = v[v.method == "full_nominal"].set_index("subject").loc[z.index]
            check(g.subject.is_unique, "One observation per person")
            for name in [
                "pattern_r",
                "weight_r",
                "gain_loss",
                "mean_r",
                "auc",
                "act",
                "ict",
                "transfer",
                "one_transfer",
            ]:
                a = z[name].dropna()
                delta = a - ref.loc[a.index, name]
                row = dict(
                    roi=roi,
                    method=method,
                    metric=name,
                    n=len(a),
                    median=a.median(),
                    minimum=a.min(),
                    maximum=a.max(),
                    avg_abs_change=delta.abs().mean(),
                    change=delta.mean(),
                    mean=a.mean(),
                )
                if len(a) > 2 and a.std() > 1e-10:
                    row.update(infer(a, 0.5 if name == "auc" else 0))
                if len(a) > 2 and delta.std() > 1e-10:
                    ci = infer(delta)
                    row.update(
                        change_lo=ci["low"],
                        change_hi=ci["high"],
                        change_boot_lo=ci["boot_low"],
                        change_boot_hi=ci["boot_high"],
                    )
                rows.append(row)
    put(tag, rows)
    print(
        pd.DataFrame(rows)
        .query(
            "roi=='ventral' and metric in ['pattern_r','weight_r','transfer','auc']"
        )[["method", "metric", "n", "median", "mean", "change", "avg_abs_change"]]
        .round(3)
        .to_string(index=False)
    )


def task(s):
    return compare(s, False)


def main():
    o, prev, *_ = paths()
    if sys.argv[1] == "controls":
        ids = js(prev / "eligible.json") + [os.environ["SUB"]]
        with ProcessPoolExecutor(5) as pool:
            d = pd.DataFrame(sum(pool.map(task, ids), []))
        d.to_csv(o / "control_scores.tsv", index=False, sep="\t")
        summarize(d, "deletion")
    else:
        target, *controls = cohort()
        d = pd.DataFrame(sum([compare(s, True) for s in controls], []))
        d.to_csv(o / "replay_scores.tsv", index=False, sep="\t")
        summarize(
            d[
                d.method.isin(
                    [
                        "full_nominal",
                        "matched_nominal",
                        "replay_nominal",
                        "replay_stamp",
                    ]
                )
            ],
            "replay",
        )
        z = pd.DataFrame(compare(target, True))
        z.to_csv(o / "target_scores.tsv", index=False, sep="\t")
        print("Target support", z.groupby("roi").support.min())


if __name__ == "__main__":
    main()
