"""Link postscan shifts with learning opportunities, behavior and bonus scores."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import pearsonr, spearmanr, ttest_ind, t, norm

from feedback import check
from history_bridge import collect, current, original
from learning_order import aligned, association, cor, fit, resample, standard, within
from manuscript_stats import interval, tsv
from premium_prediction import REGIONS, gains, compare
from source_order import order_test
from transfer import robust


PROXIES = [
    "evidence2",
    "quiz",
    "evidence1",
    "improvement",
    "key2",
    "adjusted_surprise",
    "adjusted_programmed",
    "adjusted_update",
]
EXTRA = ["letter_all", "evsi_gain", "samplingall", "letter1", "letter2"]
MODELS = [[], ["evidence2", "quiz"], *[[k] for k in PROXIES + EXTRA]]


def augment(d, folder):
    evidence = aligned(tsv(folder / "evidence.tsv"), d.index)
    choice = aligned(tsv(folder / "choice.tsv"), d.index)
    for k in ["evidence1", "evidence2", "improvement", "key1", "key2"]:
        np.testing.assert_allclose(d[k], evidence[k], atol=1e-10, rtol=0)
    d = d.join(evidence[["samplingall"]]).join(choice)
    folds = tsv(folder / "surprise.tsv")
    ref = tsv(folder / "targets_folds.tsv").query("method=='base'")
    key = ["subject", "source", "roi", "i", "j"]
    check(
        len(folds) == 608
        and set(folds.subject) == set(d.index)
        and not folds.duplicated(key).any()
        and folds.groupby(["subject", "roi"]).size().eq(8).all(),
        "Directed support",
    )
    check(len(ref) == 304 and not ref.duplicated(key).any(), "Reference support")
    terms = ["P", "U", "P_strict", "U_strict"]
    base = ref.set_index(key)
    np.testing.assert_allclose(
        folds.set_index(key).loc[base.index, terms], base[terms], atol=1e-8
    )
    for k in ["history1", "history2"]:
        check(
            folds[k].equals(folds.subject.map(d[k])),
            "ICT histories do not match imaging cache",
        )
    for r, label in REGIONS.items():
        mean = (
            folds[folds.roi == label]
            .groupby("subject")[terms + ["S", "S_strict"]]
            .mean()
            .loc[d.index]
        )
        np.testing.assert_allclose(mean.U, d[r + "_U"], atol=1e-9)
        d = d.join(mean.drop(columns="U").add_prefix(r + "_"))
    check(d.notna().all().all(), "Combined estimates missing")
    return d.drop(columns=["history1", "history2"])


def comparison(d):
    for k in ("P", "U", "S", "P_strict", "U_strict", "S_strict"):
        for r in REGIONS:
            yield dict(region=r, target=k, **interval(d[r + "_" + k]))
    for r in REGIONS:
        for a, b in [("U", "S"), ("P", "S"), ("P", "U"), ("U_strict", "S_strict")]:
            yield dict(
                region=r,
                target=a + "-" + b,
                **interval(d[r + "_" + a] - d[r + "_" + b]),
            )
    for method in ("", "_strict"):
        for a, b in [("P", "U"), ("P", "S"), ("U", "S")]:
            x = {r: d[f"{r}_{a}{method}"] - d[f"{r}_{b}{method}"] for r in REGIONS}
            for region, z in [
                ("VS-AH", x["VS"] - x["AH"]),
                ("str-hip", (x["VS"] + x["DS"] - x["AH"] - x["PH"]) / 2),
            ]:
                yield dict(region=region, target=a + "-" + b + method, **robust(z))


def replay_links(d, folder):
    draws = tsv(folder / "replay.tsv")
    check(len(draws) == 501 and set(draws) == set(d.index), "Schedule linkage")
    x = draws[d.index].to_numpy()
    np.testing.assert_allclose(x[0], d.evsi_gain, atol=1e-7)
    g = d.ict_first.to_numpy()
    z = np.array([within(row, g) for row in x])
    for key in ["slope", "quiz", "AH_U"]:
        y = within(d[key].to_numpy(), g)
        r = (z @ y) / (np.linalg.norm(z, axis=1) * np.linalg.norm(y))
        diff = z[0] - z[1:].mean(0)
        yield dict(
            target=key,
            actual=r[0],
            draws=len(r) - 1,
            mean=r[1:].mean(),
            low=np.quantile(r[1:], 0.025),
            high=np.quantile(r[1:], 0.975),
            upper_tail=(1 + sum(r[1:] >= r[0])) / len(r),
            excess_r=cor(diff, y),
        )


def gap(y, g):
    a, b = y[g], y[~g]
    test = ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval()
    return dict(difference=a.mean() - b.mean(), low=ci.low, high=ci.high, p=test.pvalue)


def residual(v, *controls):
    z = np.column_stack([np.ones(len(v)), *controls])
    return v - z @ np.linalg.lstsq(z, v, rcond=None)[0]


def group_fits(y, g, u):
    for label, m in [("ACT", ~g), ("ICT", g)]:
        x, v = u[m], y[m]
        r = pearsonr(x, v)
        ci = r.confidence_interval()
        b, h, e, deleted = fit(v, x)
        resid = residual(v, x)
        yield dict(
            first=label,
            n=len(x),
            r=r.statistic,
            r_low=ci.low,
            r_high=ci.high,
            rank=spearmanr(x, v).statistic,
            slope=b[1],
            low=b[1] - h[1],
            high=b[1] + h[1],
            sd_y=v.std(ddof=1),
            sd_u=x.std(ddof=1),
            residual_sd=np.linalg.norm(resid) / np.sqrt(len(v) - 2),
            rmse=np.mean(e**2) ** 0.5,
            delete_min=deleted[1].min(),
            delete_max=deleted[1].max(),
        )


def adjust(b, controls, allow_order=False):
    g = b.ict_first.to_numpy()
    y = b.slope.to_numpy()
    u = standard(b.AH_U.to_numpy())
    z = [standard(b[k].to_numpy()) for k in controls]
    if allow_order:
        z = z + [g * x for x in z]
    _, _, base, _ = fit(y, g)
    unadj, _, neural, _ = fit(y, g, u)
    _, _, other, _ = fit(y, g, *z)
    beta, h, err, _ = fit(y, g, *z, u)
    delta, width, e, _ = fit(y, g, *z, u, g * u)
    vals = dict(
        model="+".join(controls) or "none",
        n=len(y),
        separate_controls=allow_order,
        partial_r=cor(residual(y, g, *z), residual(u, g, *z)),
        slope=beta[-1],
        low=beta[-1] - h[-1],
        high=beta[-1] + h[-1],
        reduction=unadj[-1] - beta[-1],
        act_slope=delta[-2],
        ict_slope=delta[-1] + delta[-2],
        interaction=delta[-1],
        interaction_low=delta[-1] - width[-1],
        interaction_high=delta[-1] + width[-1],
        interaction_p=2
        * t.sf(
            abs(delta[-1]) * t.ppf(0.975, len(g) - len(delta)) / width[-1],
            len(g) - len(delta),
        ),
        controls_over_order=gains(base, other),
        added_controls=gains(neural, err),
        added_neural=gains(other, err),
        added_interaction=gains(err, e),
    )
    for name, m in [("act", ~g), ("ict", g)]:
        vals[name + "_added_controls"] = gains(neural[m], err[m])
        vals[name + "_added_neural"] = gains(other[m], err[m])
        # Within-order partial r uses separate coefficients for all controls.
        vals[name + "_partial_r"] = cor(
            residual(y[m], *[v[m] for v in z[: len(controls)]]),
            residual(u[m], *[v[m] for v in z[: len(controls)]]),
        )
    return vals


def order_correlations(b):
    """Equal joint distributions under label reassignment, not just equal slopes."""
    g = b.ict_first.to_numpy()
    u = b.AH_U.to_numpy()
    labels = np.array(list(combinations(range(len(g)), g.sum())))
    ix = np.zeros((len(labels), len(g)), bool)
    ix[np.arange(len(ix))[:, None], labels] = True
    for key in ["slope", "info_premium", "point_premium", "raw_slope", "change"]:
        y = b[key].to_numpy()

        def corr(m):
            index = np.nonzero(m)[1].reshape(len(m), -1)
            a = u[index]
            v = y[index]
            a = a - a.mean(1, keepdims=True)
            v = v - v.mean(1, keepdims=True)
            return (a * v).sum(1) / np.sqrt((a * a).sum(1) * (v * v).sum(1))

        null = corr(ix) - corr(~ix)
        r1, r0 = corr(g[None])[0], corr(~g[None])[0]
        z = (np.arctanh(r1) - np.arctanh(r0)) / np.sqrt(
            1 / (g.sum() - 3) + 1 / ((~g).sum() - 3)
        )
        yield dict(
            measure=key,
            r_delta=r1 - r0,
            assignments=len(ix),
            assignment_p=np.mean(abs(null) >= abs(r1 - r0) - 1e-12),
            fisher_z=z,
            fisher_p=2 * norm.sf(abs(z)),
        )


def links(b, variables, targets, perms):
    g = b.ict_first.to_numpy()
    for k in variables:
        x = b[k].to_numpy()
        for name in targets:
            if k == name:
                continue
            y = b[name].to_numpy()
            yield dict(
                feature=k,
                target=name,
                act_r=pearsonr(x[~g], y[~g]).statistic,
                ict_r=pearsonr(x[g], y[g]).statistic,
                **association(x, y, g, perms),
            )


def run(earlier, recent):
    tables = {}
    measures = [
        "quiz",
        "preference",
        "early",
        "late",
        "change",
        "slope",
        "evidence1",
        "evidence2",
        "improvement",
        "key2",
        "bank2",
        "surprise_update_r",
        "surprise_prob_r",
    ]
    measures += [
        k
        for k in earlier
        if k.startswith(("adjusted_", "raw_", "position_", "matched_"))
    ]
    groups = [("original", earlier), ("current", recent)]
    tables["robustness"] = []
    for label, d in groups:
        for k in ["adjusted_contrast", "adjusted_points", "adjusted_surprise"]:
            v = d[k].to_numpy()
            rng = np.random.default_rng(261233)
            null = (rng.choice([-1, 1], (99999, len(v))) @ v) / len(v)
            jack = (v.sum() - v) / (len(v) - 1)
            tables["robustness"].append(
                dict(
                    study=label,
                    measure=k,
                    median=np.median(v),
                    positive=sum(v > 0),
                    n=len(v),
                    minimum=jack.min(),
                    maximum=jack.max(),
                    flip=(1 + sum(abs(null) >= abs(v.mean()) - 1e-12)) / 100000,
                )
            )
    tables["means"] = [
        dict(
            study=s,
            measure=k,
            **interval(
                d[k],
                0.5
                if k in ["quiz", "preference", "early", "late", "key2", "bank2"]
                else 0,
            ),
        )
        for s, d in groups
        for k in measures
    ]
    tables["between"] = [
        dict(
            measure=k,
            **gap(
                np.r_[earlier[k], recent[k]],
                np.r_[np.zeros(len(earlier), bool), np.ones(len(recent), bool)],
            ),
        )
        for k in measures
    ]
    tables["consistency"] = [
        dict(study=s, measure=k, r=pearsonr(d[a], d[c]).statistic)
        for s, d in groups
        for k, a, c in [
            ("surprise", "sensitivity1", "sensitivity2"),
            ("preference", "early", "late"),
        ]
    ]
    tables["both"] = []
    for s, d in groups:
        g = d.ict_first.to_numpy()
        perm = resample(g, 49999)
        for row in links(d, PROXIES, ["slope", "quiz", "preference"], perm):
            tables["both"].append(dict(study=s, **row))
    y = recent.slope.to_numpy()
    g = recent.ict_first.to_numpy()
    u = standard(recent.AH_U.to_numpy())
    tables["by_order"] = [
        dict(measure=k, **row)
        for k in ["slope", "point_premium", "info_premium", "change", "early", "late"]
        for row in group_fits(recent[k].to_numpy(), g, u)
    ]
    tables["correlations"] = list(order_correlations(recent))
    tables["order_bridge"] = [
        dict(
            study=s,
            measure=k,
            act=d.loc[~d.ict_first, k].mean(),
            ict=d.loc[d.ict_first, k].mean(),
            **gap(d[k].to_numpy(), d.ict_first.to_numpy()),
        )
        for s, d in groups
        for k in [
            "adjusted_points",
            "adjusted_surprise",
            "adjusted_contrast",
            "quiz",
            "slope",
            "preference",
        ]
    ]
    tables["adjustment"] = [adjust(recent, k) for k in MODELS] + [
        adjust(recent, k, True)
        for k in (["evidence2"], ["quiz"], ["evidence2", "quiz"])
    ]
    perm = resample(g, 49999)
    tables["transfer"] = list(comparison(recent))
    paired = pd.DataFrame({k + "_U": recent["AH_" + k] for k in ["S", "P", "U"]})
    tables["relative"] = compare(paired, y, g, [("U", "S"), ("U", "P"), ("S", "P")])
    tables["specific_adjustment"] = [adjust(recent, [k]) for k in ["AH_S", "AH_P"]] + [
        adjust(recent, ["AH_S", "AH_P"])
    ]
    tables["specificity"] = list(
        links(
            recent,
            ["AH_" + k for k in ("P", "U", "S", "P_strict", "U_strict", "S_strict")],
            ["slope", "quiz"],
            perm,
        )
    )
    tables["strategy"] = list(links(recent, EXTRA, ["slope", "quiz", "AH_U"], perm))
    tables["neural"] = list(
        links(recent, PROXIES, ["AH_U", "info_premium", "point_premium"], perm)
    )
    tables["decompose"] = list(
        links(
            recent,
            ["AH_U", "train_ACT", "train_ICT", "ICT1", "ICT2", "ACT1", "ACT2"],
            ["slope", "early", "late", "info_premium", "point_premium", "raw_slope"],
            perm,
        )
    )
    tables["order"] = []
    for key in [
        *PROXIES,
        "AH_U",
        "slope",
        "early",
        "late",
        "preference",
        "info_premium",
        "point_premium",
    ]:
        x = recent[key].to_numpy()
        tables["order"].append(
            dict(measure=key, act=x[~g].mean(), ict=x[g].mean(), **order_test(x, g))
        )
    check(
        abs(cor(within(y, g), within(u, g)) - tables["adjustment"][0]["partial_r"])
        < 1e-10,
        "Order partial correlation",
    )
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["earlier", "highres", "postscan", "dynamics", "inputs", "output"]:
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    old, a, m1 = collect(args.earlier, original(args.earlier), 3)
    path = args.highres / "ExperimentFiles/Behavior"
    new, b, m2 = collect(path, current(args.postscan, args.dynamics), 4)
    new = augment(new, args.inputs)
    tables = run(old, new)
    tables["replay"] = list(replay_links(new, args.inputs))
    tables["matching"] = [
        dict(
            study=s,
            draws=len(v),
            mean=v.mean(),
            q025=np.quantile(v, 0.025),
            q975=np.quantile(v, 0.975),
            positive=(v > 0).mean(),
        )
        for s, v in [("original", m1), ("current", m2)]
    ]
    tables["support"] = [
        dict(study=s, **row)
        for s, data in [("original", a), ("current", b)]
        for row in data
    ]
    args.output.mkdir(mode=0o700, exist_ok=False)
    for file, data in [("original", old), ("current", new)]:
        data.to_csv(args.output / (file + ".tsv"), sep="\t", index_label="person")
    out = args.output / "aggregate"
    out.mkdir()
    for key, rows in tables.items():
        d = pd.DataFrame(rows)
        check(not {"person", "subject", "code"} & set(d), "Private index")
        d.to_csv(out / (key + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
