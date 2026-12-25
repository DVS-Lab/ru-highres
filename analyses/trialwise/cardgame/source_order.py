"""Within-person source contrasts and counterbalancing diagnostics."""

from itertools import combinations
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, binomtest
from decode_card import signflip
from feedback import check
from manuscript_stats import tsv, holm
from prepare import js
from study import infer, put, A, ICT


def setup():
    o, prev, gap, w, g = [Path(os.environ[k]) for k in ["O", "PREV", "GAP", "W", "G"]]
    ids = js(prev / "eligible.json")
    check(
        len(ids) == len(set(ids))
        and set(ids) <= set(js(w / "groups.json")["screen19"]),
        "Roster",
    )
    return o, prev, gap, w, g, ids


def order_for(d):
    runs = d[["scan", "task", "run"]].drop_duplicates().sort_values("scan")
    check(
        runs.scan.tolist() == [1, 2, 3, 4] and runs.run.tolist() == [1, 1, 2, 2],
        "Target positions",
    )
    check(runs.task.tolist() in [[A, ICT] * 2, [ICT, A] * 2], "Counterbalance")
    return int(runs.task.iloc[0] == A)


def changes(z):
    # The last two axes must be source run and target task, in that order.
    check(z.shape[-2:] == (2, 2) and np.isfinite(z).all(), "Missing pair")
    a, u = np.moveaxis(z[..., 1, :] - z[..., 0, :], -1, 0)
    return dict(act=a, ict=u, contrast=a - u, sum_components=a + u)


def order_test(y, flag):
    flag = np.asarray(flag, bool)
    x = np.asarray(y)
    a, b = x[flag], x[~flag]
    test = ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval()
    idx = np.array(list(combinations(range(len(x)), len(a))))
    total = x[idx].sum(1)
    dist = total / len(a) - (x.sum() - total) / len(b)
    delta = a.mean() - b.mean()
    return dict(
        difference=delta,
        welch_low=ci.low,
        welch_high=ci.high,
        assignment_p=np.mean(abs(dist) >= abs(delta) - 1e-12),
        assignments=len(dist),
        balanced=(a.mean() + b.mean()) / 2,
    )


def get_cube(d, ids):
    x = d.pivot(index="subject", columns=["source", "task", "run"], values="adjusted")
    cols = pd.MultiIndex.from_product([["first", "second"], [A, ICT], [1, 2]])
    check(
        set(x.index) == set(ids) and set(x.columns) == set(cols), "Incomplete fold grid"
    )
    v = x.loc[ids, cols].to_numpy().reshape(len(ids), 2, 2, 2)
    check(np.isfinite(v).all(), "Nonfinite folds")
    return v


def main():
    o, prev, gap, w, g, ids = setup()
    t = tsv(prev / "trials.tsv")
    order = np.array([order_for(t[t.subject == s]) for s in ids], bool)
    for s in ids:
        q = tsv(gap / "clocks.tsv")
        check(
            q[(q.subject == s) & (q.task == "card")].scan.tolist() == [5, 6],
            "Unexpected source order",
        )
    fold = tsv(prev / "scores.tsv")
    d = fold[
        fold.source.isin(["first", "second"]) & fold.target.isin(["points", "shift_pp"])
    ]
    z = get_cube(d.query("roi=='ventral' and model=='pattern'"), ids)
    m = z.mean(3)
    ref = tsv(gap / "order_scores.tsv").query("roi=='ventral' and estimator=='film'")
    for j in [1, 2]:
        np.testing.assert_allclose(
            m[:, j - 1, :],
            ref[ref.run == j].set_index("subject").loc[ids, ["act", "ict"]],
            atol=1e-9,
        )
    diff = changes(m)
    pd.DataFrame(dict(subject=ids, act_first=order.astype(int), **diff)).to_csv(
        o / "paired.tsv", sep="\t", index=False
    )
    parts = []
    for k, v in diff.items():
        parts.append(
            dict(
                metric=k,
                **infer(v),
                exact=signflip(v),
                sign_p=binomtest(sum(v > 0), len(v)).pvalue,
            )
        )
    for r, p in zip(parts[:2], holm([v["exact"] for v in parts[:2]])):
        r["holm_two"] = p
    put("components", parts)
    a, u = diff["act"], diff["ict"]
    put(
        "joint",
        [
            dict(
                n=len(a),
                act_up_ict_down=sum((a > 0) & (u < 0)),
                both_up=sum((a > 0) & (u > 0)),
                both_down=sum((a < 0) & (u < 0)),
                act_down_ict_up=sum((a < 0) & (u > 0)),
                r=np.corrcoef(a, u)[0, 1],
            )
        ],
    )
    groups = []
    tests = []
    for name, x in [
        ("both", m),
        ("early", z[:, :, :, 0]),
        ("late", z[:, :, :, 1]),
        ("late_minus_early", z[:, :, :, 1] - z[:, :, :, 0]),
    ]:
        for k, v in changes(x).items():
            tests.append(dict(target_runs=name, metric=k, **order_test(v, order)))
            for group, sel in [
                ("all", np.ones(len(ids), bool)),
                ("ACT_first", order),
                ("ICT_first", ~order),
            ]:
                groups.append(
                    dict(target_runs=name, metric=k, group=group, **infer(v[sel]))
                )
    put("order_strata", groups)
    put("order_interactions", tests)
    rows = []
    for (roi, model), q in d.groupby(["roi", "model"]):
        v = get_cube(q, ids).mean(3)
        for k, b in changes(v).items():
            rows.append(dict(roi=roi, model=model, metric=k, **infer(b)))
        if model == "pattern" and roi != "ventral":
            rows.append(
                dict(
                    roi=roi,
                    model="VS_minus_roi",
                    metric="contrast",
                    **infer(diff["contrast"] - changes(v)["contrast"]),
                )
            )
    put("controls", rows)
    print("Reproduced all prior source components", len(ids), order.sum(), flush=True)


if __name__ == "__main__":
    main()
