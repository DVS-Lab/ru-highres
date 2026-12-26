"""Paired regional slopes and mean feedback contrasts from frozen A1 estimates."""

from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import f

from cohorts import groups, stats
from feedback import check
from manuscript_stats import holm, tsv
from study import A, ICT, put

ROIS = ["ventral", "dorsal"]
TASKS = [A, ICT]


def cube(d, ids, column):
    # Reject duplicate/missing cells rather than implicitly averaging over them.
    order = pd.MultiIndex.from_product(
        [ids, ROIS, TASKS, [1, 2]], names=["subject", "roi", "task", "run"]
    )
    part = d[d.subject.isin(ids) & d.roi.isin(ROIS)]
    v = part.set_index(order.names, verify_integrity=True)[column].reindex(order)
    check(
        len(part) == len(order) and np.isfinite(v).all(),
        "Incomplete within-person design",
    )
    return v.to_numpy().reshape(len(ids), 2, 2, 2)


def factorial(x):
    """Remove both within-subject main effects before forming interaction SS."""
    n = len(x)
    z = (
        x
        - x.mean(1, keepdims=True)
        - x.mean(2, keepdims=True)
        + x.mean((1, 2), keepdims=True)
    )
    effect = z.mean(0)
    ss = n * np.square(effect).sum()
    err = np.square(z - effect).sum()
    value = ss / (err / (n - 1))
    return dict(
        F=value,
        df1=1,
        df2=n - 1,
        F_p=f.sf(value, 1, n - 1),
        partial_eta2=ss / (ss + err),
    )


def contrasts(x):
    vs, ds = x[:, 0], x[:, 1]
    diff = vs - ds
    components = dict(
        VS_ACT=vs[:, 0],
        DS_ACT=ds[:, 0],
        VS_ICT=vs[:, 1],
        DS_ICT=ds[:, 1],
        ACT_gap=diff[:, 0],
        ICT_gap=diff[:, 1],
        average_gap=diff.mean(1),
        interaction=diff[:, 0] - diff[:, 1],
        VS_task=vs[:, 0] - vs[:, 1],
        DS_task=ds[:, 0] - ds[:, 1],
    )
    np.testing.assert_allclose(
        components["interaction"],
        components["VS_task"] - components["DS_task"],
        atol=1e-12,
    )
    return components


def summarize(x, sample, method, run):
    results = {}
    for label, v in contrasts(x).items():
        r = dict(
            sample=sample, method=method, run=run, contrast=label, **stats(v, flip=True)
        )
        r["dz"] = v.mean() / v.std(ddof=1)
        if label == "interaction":
            r.update(factorial(x))
            np.testing.assert_allclose(
                [r["F"], r["F_p"]], [r["t"] ** 2, r["p"]], atol=1e-10
            )
        results[label] = r
    names = ["ACT_gap", "ICT_gap"]
    for label, q in zip(
        names, holm(np.array([results[k]["p"] for k in names])), strict=True
    ):
        results[label]["holm2"] = q
    return list(results.values())


def compute(method):
    folder = Path(os.environ["PRIOR"])
    values = tsv(folder / ("cells.tsv" if method == "mean" else "slopes.tsv"))
    values = values[values.spec.eq("adjusted")]
    if method != "mean":
        values = values[
            values.target == values.task.map({A: "points", ICT: "expectedness"})
        ]
    out = []
    samples = groups()
    x = cube(values, samples["complete"], method)
    for name, ids in samples.items():
        z = x[[samples["complete"].index(i) for i in ids]]
        for run, b in [
            ("both", z.mean(-1)),
            ("first", z[..., 0]),
            ("second", z[..., 1]),
        ]:
            out.extend(summarize(b, name, method, run))
        # A direct test of a change across repetitions, not differences in significance.
        change = (
            contrasts(z[..., 1])["interaction"] - contrasts(z[..., 0])["interaction"]
        )
        out.append(
            dict(
                sample=name,
                method=method,
                run="second_minus_first",
                contrast="interaction",
                **stats(change, flip=True),
            )
        )
    return out


def verify(d):
    folder = Path(os.environ["PRIOR"]) / "export"
    post = tsv(folder / "posthoc.tsv")
    spec = tsv(folder / "specificity.tsv")
    first = tsv(folder / "regional.tsv")
    means = tsv(folder / "response.tsv")
    check_rows = 0
    for row in d[d.run == "both"].itertuples():
        method = row.method
        code = row.contrast
        if code in ["VS_ACT", "VS_ICT", "DS_ACT", "DS_ICT"]:
            region, task = code.split("_")
            roi = "ventral" if region == "VS" else "dorsal"
            label = "points" if task == "ACT" else "expectedness"
            if method == "mean":
                match = means[
                    (means.roi == roi)
                    & (means.task == (A if task == "ACT" else ICT))
                    & (means.term == "mean")
                    & (means.spec == "adjusted")
                ]
            else:
                match = first[
                    (first.roi == roi)
                    & (first.target == label)
                    & (first.method == method)
                    & (first.spec == "adjusted")
                ]
        elif method != "mean" and code in ["ACT_gap", "ICT_gap"]:
            label = "points" if code == "ACT_gap" else "expectedness"
            match = post[
                (post.method == method)
                & (post.roi == "dorsal")
                & (post.target == label)
                & (post.comparison == "VS_minus_region")
            ]
        elif method != "mean" and code == "average_gap":
            match = spec[
                (spec.method == method)
                & (spec.other == "dorsal")
                & (spec.spec == "adjusted")
            ]
        else:
            continue
        cols = ["mean", "low", "high", "p"]
        ref = match[match["sample"] == row.sample][cols].to_numpy()
        np.testing.assert_allclose(ref, [[getattr(row, k) for k in cols]], atol=1e-9)
        check_rows += 1
    check(check_rows == 54, "Prior output coverage")
    print("A1 summaries checked", check_rows)


def money():
    o = Path(os.environ["MONEY"])
    d = tsv(o / "monetary.tsv")
    a = d[d.roi.isin(ROIS)].pivot(
        index="subject", columns=["roi", "run"], values="adjusted"
    )
    ids = groups()["paired"]
    check(
        set(a.index) == set(ids) and a.shape == (17, 4) and a.notna().all().all(),
        "Monetary sample",
    )
    z = a.ventral.mean(1) - a.dorsal.mean(1)
    r = stats(z, flip=True)
    old = tsv(o / "export/money.tsv").set_index("region").loc["VS_minus_dorsal"]
    for k in ("mean", "low", "high", "p", "exact"):
        np.testing.assert_allclose(r[k], old[k], atol=1e-9)
    return dict(**r, holm4=old.holm4)


def main():
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(compute, ["ar", "film", "mean"]), [])
    d = pd.DataFrame(rows)
    verify(d)
    ref = money()
    put("striatum", rows)
    put("card_reference", [ref])
    print("Verified", len(rows), "contrasts and A3 reference", flush=True)


if __name__ == "__main__":
    main()
