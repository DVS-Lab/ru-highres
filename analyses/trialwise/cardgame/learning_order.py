"""Order-adjusted associations, not a causal mediation analysis."""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, t

from feedback import check
from main_context import original
from manuscript_stats import holm, tsv
from source_order import order_test
from study import infer, put

LEADS = ("evidence1", "sampling1")


def aligned(frame, people):
    # Older pandas exports can omit the index name after roster reordering.
    index = frame.rename(
        columns={"Unnamed: 0": "subject", "Unnamed: 1": "subject"}
    ).set_index("subject", verify_integrity=True)
    check(set(index.index) == set(people), "Roster mismatch")
    return index.loc[people]


def read():
    w, a, first = original()
    p = first.index
    o = Path(os.environ["O"])
    x = pd.concat(
        [aligned(tsv(o / f"{k}.tsv"), p) for k in ["evidence", "choice"]],
        axis=1,
    )
    neural = tsv(o / "neural.tsv")
    scores = {k: aligned(v, p).drop(columns="spec") for k, v in neural.groupby("spec")}
    qc = a.groupby("subject")[["fd50", "ventral_tsnr"]].mean().loc[p]
    qc["correlation"] = tsv(w / "target.tsv").groupby("subject").adjusted.mean().loc[p]
    check(
        all(np.isfinite(f.values).all() for f in [x, qc, *scores.values()]),
        "Missing data",
    )
    check(len(p) == 19 and first.sum() == 11, "Order audit")
    # Keep ICT first positive throughout, including order tests.
    return x, scores, qc, (~first).to_numpy()


def standard(x):
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)


def within(x, g):
    return x - np.where(g, x[g].mean(), x[~g].mean())


def cor(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


def resample(g, n, bootstrap=False):
    rng = np.random.default_rng(261232 + int(bootstrap))
    idx = np.tile(np.arange(len(g)), (n, 1))
    for mask in [g, ~g]:
        block = idx[:, mask]
        idx[:, mask] = (
            rng.choice(block[0], size=block.shape)
            if bootstrap
            else rng.permuted(block, axis=1)
        )
    return idx


def fit(y, *xs):
    """HC3 with a finite df t reference; exact omitted-person errors for OLS."""
    z = np.column_stack([np.ones(len(y)), *xs])
    check(np.linalg.matrix_rank(z) == z.shape[1], "Rank loss")
    op = np.linalg.pinv(z)
    b = op @ y
    h = np.diag(z @ op)
    check(max(h) < 1 - 1e-8, "Isolated observation")
    error = (y - z @ b) / (1 - h)
    se = np.linalg.norm(op * error, axis=1)
    half = t.ppf(0.975, len(y) - len(b)) * se
    return b, half, error, b[:, None] - op * error


def association(x, y, g, perm):
    x = standard(x)
    a, b = within(x, g), within(y, g)
    r = cor(a, b)
    null = a[perm] @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    coef, half, e, deleted = fit(y, g, x)
    delta, width, _, _ = fit(y, g, x, g * x)
    _, _, base, _ = fit(y, g)

    def slope(z):
        return fit(y[z], x[z])[0][1]

    return dict(
        n=len(x),
        slope=coef[2],
        low=coef[2] - half[2],
        high=coef[2] + half[2],
        partial_r=r,
        raw_r=cor(standard(x), standard(y)),
        partial_rank=cor(within(rankdata(x), g), within(rankdata(y), g)),
        perm_p=(1 + np.sum(abs(null) >= abs(r) - 1e-12)) / (1 + len(null)),
        act_slope=slope(~g),
        ict_slope=slope(g),
        interaction=delta[-1],
        interaction_low=delta[-1] - width[-1],
        interaction_high=delta[-1] + width[-1],
        loo_min=deleted[2].min(),
        loo_max=deleted[2].max(),
        order_mse=np.mean(base**2),
        augmented_mse=np.mean(e**2),
        mse_saved=np.mean(base**2 - e**2),
    )


def attenuation(y, g, x, idx):
    initial = y[g].mean() - y[~g].mean()
    beta, half, e, _ = fit(y, g, x)
    design = np.column_stack([np.ones(len(y)), g, x])
    z = design[idx]
    # Resample people within order, not runs or individual trials.
    valid = np.linalg.matrix_rank(z) == z.shape[-1]
    check(valid.mean() > 0.98, "Unstable bootstrap")
    gap = (np.linalg.pinv(z[valid]) @ y[idx[valid]][:, :, None])[:, 1, 0]
    draws = y[idx[valid]]
    reduced = draws[:, g].mean(1) - draws[:, ~g].mean(1) - gap
    q = np.quantile(reduced, [0.025, 0.975])
    return dict(
        original=initial,
        adjusted=beta[1],
        low=beta[1] - half[1],
        high=beta[1] + half[1],
        reduction=initial - beta[1],
        reduction_low=q[0],
        reduction_high=q[1],
        bootstraps=valid.sum(),
        mse=np.mean(e**2),
    )


def describe(x, scores, g):
    rows = []
    for k in x:
        v = x[k].to_numpy()
        rows.append(
            dict(
                measure=k,
                **infer(v),
                sd=v.std(ddof=1),
                ict_first=v[g].mean(),
                act_first=v[~g].mean(),
                **order_test(v, g),
            )
        )
    put("evidence_order", rows)
    comparisons = []
    for v, w in [
        ("sampling1", "sampling2"),
        ("letter1", "letter2"),
        ("skill1", "skill2"),
        ("evidence1", "evidence2"),
        ("evidence1", "skill2"),
        ("evidence1", "sampling1"),
        ("evidence1", "letter1"),
        ("sampling1", "letter1"),
    ]:
        comparisons.append(
            dict(
                a=v, b=w, **association(x[v].values, x[w].values, g, resample(g, 19999))
            )
        )
    put("consistency", comparisons)
    rows = []
    for k, y in scores.items():
        for m in (
            ["VS", "VS_P", "VS_U", "AH", "D"]
            if k
            in ["original", "ACT_change", "ICT_change", "ACT1", "ACT2", "ICT1", "ICT2"]
            else ["VS"]
        ):
            v = y[m].values
            stats = order_test(v, g)
            for name, z in [("all", v), ("ICT_first", v[g]), ("ACT_first", v[~g])]:
                rows.append(
                    dict(
                        spec=k,
                        metric=m,
                        group=name,
                        **infer(z),
                        **(stats if name == "all" else {}),
                    )
                )
    put("neural_order", rows)


def analyze(x, scores, qc, g):
    perm = resample(g, 49999)
    idx = resample(g, 10000, True)
    rows = []
    controls = []
    gaps = []
    for spec, z in scores.items():
        for measure in x if spec == "original" else LEADS:
            for metric in (
                ["VS", "VS_P", "VS_U", "AH", "D"] if measure in LEADS else ["VS"]
            ):
                y = z[metric].values
                v = x[measure].values
                rows.append(
                    dict(
                        spec=spec,
                        measure=measure,
                        metric=metric,
                        **association(v, y, g, perm),
                    )
                )
        y = z.VS.values
        for m in [*LEADS, "joint"]:
            feature = x[list(LEADS)] if m == "joint" else x[[m]]
            gaps.append(
                dict(
                    spec=spec,
                    measure=m,
                    **attenuation(y, g, standard(feature.values), idx),
                )
            )
    primary = [
        r
        for r in rows
        if r["spec"] == "original" and r["metric"] == "VS" and r["measure"] in LEADS
    ]
    check(len(primary) == 2, "Lead measures")
    for r, p in zip(primary, holm([r["perm_p"] for r in primary]), strict=True):
        r["two_test_p"] = p
    put("links", rows)
    put("attenuation", gaps)
    for m in LEADS:
        for k in [*qc, "balance1"]:
            cov = qc[k] if k in qc else x[k]
            beta, width, _, _ = fit(
                scores["original"].VS.values,
                g,
                standard(cov.values),
                standard(x[m].values),
            )
            controls.append(
                dict(
                    measure=m,
                    control=k,
                    slope=beta[-1],
                    low=beta[-1] - width[-1],
                    high=beta[-1] + width[-1],
                    order=beta[1],
                )
            )
    put("controls", controls)


if __name__ == "__main__":
    x, scores, qc, g = read()
    if sys.argv[1] == "describe":
        describe(x, scores, g)
    elif sys.argv[1] == "links":
        analyze(x, scores, qc, g)
    else:
        raise ValueError(sys.argv[1])
    print("Order and alignment checked", len(g))
