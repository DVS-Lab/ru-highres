"""Chronological pairing of the original two-task transfer folds."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from feedback import check
from manuscript_stats import tsv
from prepare import js
from study import A, ICT, infer, put
from source_order import order_for, order_test
from transfer import robust
from source_diagnostics import adjusted

METRICS = ["VS_P", "VS_U", "AH_P", "AH_U", "VS", "AH", "P", "U", "D"]


def original():
    w = Path(os.environ["W"])
    people = js(w / "groups.json")["screen19"]
    audit = tsv(w / "audit.tsv")
    d = audit[audit.subject.isin(people)].copy()
    d["run"] = d.key.str.rsplit("_", n=1).str[-1].astype(int)
    check(
        len(d) == 4 * len(people) and not d.duplicated(["subject", "scan"]).any(),
        "Main acquisitions",
    )
    clocks = tsv(Path(os.environ["GAP"]) / "clocks.tsv")
    for s in people:
        a = d[d.subject == s].sort_values("scan")
        b = clocks[(clocks.subject == s) & (clocks.scan <= 4)].sort_values("scan")
        np.testing.assert_array_equal(a.task, b.task)
    first = pd.Series({s: bool(order_for(d[d.subject == s])) for s in people})
    return w, d, first


def assemble(f, order):
    cols = ["subject", "source", "i", "j"]
    check(
        f.source.isin(["ACT", "ICT"]).all()
        and f.i.isin([1, 2]).all()
        and f.j.isin([1, 2]).all(),
        "Invalid fold",
    )
    x = f.pivot(index=cols, columns="roi", values=["P", "U"])
    check(
        len(x) == len(order) * 8
        and set(x.index.get_level_values(0)) == set(order.index),
        "Incomplete folds",
    )
    q = pd.DataFrame(
        {
            r + "_" + k: x[k, roi]
            for r, roi in [("VS", "ventral"), ("AH", "anterior")]
            for k in ["P", "U"]
        }
    ).reset_index()
    check(np.isfinite(q[["VS_P", "VS_U", "AH_P", "AH_U"]]).all().all(), "Missing value")
    for r in ["VS", "AH"]:
        q[r] = q[r + "_P"] - q[r + "_U"]
    for k in ["P", "U"]:
        q[k] = q["VS_" + k] - q["AH_" + k]
    q["D"] = q.VS - q.AH
    np.testing.assert_allclose(q.D, q.P - q.U, atol=1e-12)
    first = q.subject.map(order)
    train_first = q.source.eq("ACT") == first
    q["train_scan"] = 2 * q.i - train_first.astype(int)
    q["test_scan"] = 2 * q.j - (~train_first).astype(int)
    q["forward"] = q.train_scan < q.test_scan
    q["act_before"] = q.forward == q.source.eq("ACT")
    q["pair"] = q[["train_scan", "test_scan"]].min(axis=1) * 10 + q[
        ["train_scan", "test_scan"]
    ].max(axis=1)
    check(
        q.groupby(["subject", "pair"]).size().eq(2).all()
        and set(q.pair) == {12, 14, 23, 34},
        "Chronology",
    )
    return q


def read_scores(w, first, model=24):
    d = tsv(w / "folds.tsv")
    f = d[
        d.subject.isin(first.index)
        & (d.model == model)
        & d.roi.isin(["ventral", "anterior"])
    ]
    return assemble(f, first)


def mean_person(q, first):
    z = q.groupby("subject")[METRICS].mean().loc[first.index]
    check(np.isfinite(z.values).all(), "Missing person")
    return z


def balance(v, flag):
    rng = np.random.default_rng(38910)
    x = np.array(v)
    z = np.array(flag, bool)
    a, b = x[z], x[~z]
    draws = sum(rng.choice(g, (5000, len(g))).mean(1) for g in [a, b]) / 2
    return dict(
        balanced_low=np.quantile(draws, 0.025), balanced_high=np.quantile(draws, 0.975)
    )


def stratify(d, first, name, keys=METRICS):
    rows = []
    for k in keys:
        x = d.loc[first.index, k]
        for tag, t in [("all", x), ("ACT_first", x[first]), ("ICT_first", x[~first])]:
            rows.append(dict(spec=name, metric=k, group=tag, **infer(t)))
    return rows


def comparisons(q, first):
    def avg(x):
        return mean_person(x, first)

    edges = {str(k): avg(q[q.pair == k]) for k in [12, 23, 34, 14]}
    edges["adjacent"] = avg(q[q.pair != 14])
    edges["adjacent_minus_far"] = edges["adjacent"] - edges["14"]
    edges["late_minus_early"] = edges["34"] - edges["12"]
    edges["inner_minus_outer"] = edges["23"] - (edges["12"] + edges["34"]) / 2
    for k in ["forward", "act_before"]:
        edges[k] = avg(q[q[k]])
        edges["not_" + k] = avg(q[~q[k]])
        edges[k + "_difference"] = edges[k] - edges["not_" + k]
    for source in ("ACT", "ICT"):
        d = q[q.source == source]
        edges[source] = avg(d)
        edges[source + "_train_change"] = avg(d[d.i == 2]) - avg(d[d.i == 1])
        edges[source + "_test_change"] = avg(d[d.j == 2]) - avg(d[d.j == 1])
    edges["direction_difference"] = edges["ACT"] - edges["ICT"]
    return edges


def main():
    w, a, first = original()
    q = read_scores(w, first)
    baseline = mean_person(q, first)
    ref = tsv(Path(os.environ["GAP"]) / "main.tsv").query("clock=='film'")
    for roi, k in [("ventral", "VS"), ("anterior", "AH")]:
        np.testing.assert_allclose(
            baseline[k],
            ref[ref.roi == roi].set_index("subject").loc[first.index, "diff"],
            atol=1e-8,
        )
    print(
        "Reproduced full original sample",
        len(first),
        first.sum(),
        baseline.D.mean(),
        (baseline.D > 0).sum(),
        flush=True,
    )
    folds = comparisons(q, first)
    folds["original"] = baseline
    folds["motion6"] = mean_person(read_scores(w, first, 6), first)
    rows = []
    tests = []
    for name, z in folds.items():
        rows.extend(stratify(z, first, name))
        keys = METRICS if name == "original" else ["D"]
        for k in keys:
            tests.append(
                dict(
                    spec=name,
                    metric=k,
                    **order_test(z[k], first),
                    **balance(z[k], first),
                )
            )
    put("main_order", rows)
    put("main_moderation", tests)
    put(
        "main_influence",
        [
            dict(spec=k, **robust(folds[k].D))
            for k in [
                "original",
                "14",
                "adjacent",
                "adjacent_minus_far",
                "act_before_difference",
                "forward_difference",
            ]
        ],
    )
    q.to_csv(Path(os.environ["O"]) / "ordered_folds.tsv", sep="\t", index=False)
    cov = tsv(w / "target.tsv").groupby("subject").adjusted.mean().loc[first.index]
    z = a.groupby("subject").mean(numeric_only=True).loc[first.index]
    y = a.pivot(index="subject", columns=["task", "run"], values="fd50").loc[
        first.index
    ]
    diff = y[A].mean(1) - y[ICT].mean(1)
    quality = dict(
        mean_high_fd=z.fd50,
        task_high_fd_difference=diff,
        AH_coverage=z.anterior,
        VS_tsnr=z.ventral_tsnr,
        AH_tsnr=z.anterior_tsnr,
        P_U_correlation=cov,
    )
    out = []
    for k, v in quality.items():
        if v.std() < 1e-9:
            continue
        model = adjusted(
            baseline.D.values,
            np.column_stack([first.astype(float) - 0.5, v - v.mean()]),
        )
        out.append(
            dict(
                measure=k,
                ACT_first=v[first].mean(),
                ICT_first=v[~first].mean(),
                **order_test(v, first),
                **model,
            )
        )
    put("main_balance", out)


if __name__ == "__main__":
    main()
