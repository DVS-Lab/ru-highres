"""Postscan learning and premium choice vs the frozen regional contrast."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr, rankdata, f as f_dist

from decode_card import signflip
from feedback import check
from learning_order import (
    association,
    attenuation,
    cor,
    fit,
    resample,
    standard,
    within,
)
from main_context import METRICS, mean_person
from manuscript_stats import tsv
from source_order import order_test
from study import infer


def score(accuracy, ease, trials):
    a = np.asarray(accuracy, float)
    e = np.asarray(ease)
    check(
        a.shape == e.shape == (12,) and np.isin([a, e], [0, 1]).all() and e.sum() == 8,
        "Quiz support",
    )
    c, x, price, rt = np.array(
        [[t[k] for k in ("condition", "exchange", "price", "RT")] for t in trials],
        float,
    ).T
    check(
        len(c) == 108
        and (c == 1).sum() == (c == 2).sum() == 54
        and np.isin(x, [0, 1]).all()
        and np.isfinite(rt).all()
        and (rt > 0).all()
        and np.isin(price - 2 * x, [1, 3, 5]).all(),
        "WTP support",
    )
    # Condition identifies the more expensive task, not the chosen task.
    act, ict = x[c == 1], x[c == 2]
    d = act - ict
    return dict(
        quiz=a.mean(),
        easy=a[e == 1].mean(),
        hard=a[e == 0].mean(),
        easy_minus_hard=a[e == 1].mean() - a[e == 0].mean(),
        act_premium=act.mean(),
        ict_premium=ict.mean(),
        wtp=d.mean(),
        quiz_first=a[:6].mean(),
        quiz_last=a[6:].mean(),
        wtp_first=d[:27].mean(),
        wtp_last=d[27:].mean(),
        quiz_gap=a[6:].mean() - a[:6].mean(),
    )


def split_check(root, ids, n=5000):
    """Randomly halve within person and ease or premium condition, not by item ID."""
    rng = np.random.default_rng(261230)
    scores = {"quiz": [], "wtp": []}

    def halves(x):
        return rng.permuted(np.tile(x, (n, 1)), axis=1).reshape(n, 2, -1).mean(axis=2)

    for s in ids:
        code = s.removeprefix("sub-")
        d = root / "__fromScanner/ExperimentFiles/BehavioralData" / code
        q = loadmat(d / f"{code}_BonusGame.mat", simplify_cells=True)
        w = loadmat(d / f"{code}_wtp.mat", simplify_cells=True)["data"]
        a, e = q["accuracy"], q["trialease"]
        scores["quiz"].append((2 * halves(a[e == 1]) + halves(a[e == 0])) / 3)
        scores["wtp"].append(
            halves([r["exchange"] for r in w if r["condition"] == 1])
            - halves([r["exchange"] for r in w if r["condition"] == 2])
        )
    for name, vals in scores.items():
        h = np.stack(vals)
        h -= h.mean(0)
        denom = np.prod(np.linalg.norm(h, axis=0), axis=1)
        r = (h[:, :, 0] * h[:, :, 1]).sum(0)[denom > 0] / denom[denom > 0]
        yield dict(
            measure=name,
            splits=n,
            defined=len(r),
            median=np.median(r),
            p05=np.quantile(r, 0.05),
            p95=np.quantile(r, 0.95),
        )


def person(root, subject):
    label = subject.removeprefix("sub-")
    check(label.isdigit(), "Invalid subject key")
    scanner = root / "__fromScanner" / "ExperimentFiles"
    folder = scanner / "BehavioralData" / label
    q = loadmat(folder / f"{label}_BonusGame.mat", simplify_cells=True)
    w = loadmat(folder / f"{label}_wtp.mat", simplify_cells=True)
    b = score(q["accuracy"], q["trialease"], w["data"])
    logs = root / "ExperimentFiles" / "Behavior" / label
    names = {f.stem for f in logs.glob("*feedback_*.mat")}
    start = f"{label}_inffeedback_1" in names
    tasks = ["inf", "aff"] if start else ["aff", "inf"]
    check(
        names == {f"{label}_{task}feedback_{i}" for i, task in enumerate(tasks * 2, 1)},
        "Physical task order",
    )
    return dict(subject=subject, ict_first=start, **b)


def load_inputs(root, roster, folds, reference):
    ids = json.loads(roster.read_text())["screen19"]
    check(len(ids) == len(set(ids)) == 19, "Screened cohort")
    b = pd.DataFrame([person(root, s) for s in ids]).set_index("subject")
    csv = pd.read_csv(
        root / "__fromScanner/ExperimentFiles/wtp_data.csv",
        header=None,
        names=["code", "legacy"],
    )
    check(csv.code.is_unique, "Repeated WTP summary")
    np.testing.assert_allclose(
        b.wtp,
        csv.set_index("code").legacy.loc[b.index.str.removeprefix("sub-").astype(int)],
        atol=5.01e-7,
        rtol=0,
    )
    f = tsv(folds)
    check(
        set(f.subject) == set(ids)
        and len(f) == 8 * len(ids)
        and not f.duplicated(["subject", "source", "i", "j"]).any()
        and f.source.isin(["ACT", "ICT"]).all()
        and f.i.isin([1, 2]).all()
        and f.j.isin([1, 2]).all()
        and np.isfinite(f[METRICS]).all().all(),
        "Invalid directed folds",
    )
    first = f.source.eq("ICT") == f.subject.map(b.ict_first)
    check(
        (f.train_scan == 2 * f.i - first.astype(int)).all()
        and (f.test_scan == 2 * f.j - (~first).astype(int)).all()
        and (
            f.pair
            == 10 * f[["train_scan", "test_scan"]].min(axis=1)
            + f[["train_scan", "test_scan"]].max(axis=1)
        ).all(),
        "Imaging and behavioral order disagree",
    )
    for region in ["VS", "AH"]:
        np.testing.assert_allclose(
            f[region], f[region + "_P"] - f[region + "_U"], atol=1e-12
        )
    for target in ["P", "U"]:
        np.testing.assert_allclose(
            f[target], f["VS_" + target] - f["AH_" + target], atol=1e-12
        )
    np.testing.assert_allclose(f.D, f.VS - f.AH, atol=1e-12)

    def avg(d):
        return mean_person(d, b.ict_first)

    z = avg(f)
    checkref = tsv(reference).query("spec=='original'").set_index(["group", "metric"])
    for label, v in [
        ("all", z),
        ("ICT_first", z[b.ict_first]),
        ("ACT_first", z[~b.ict_first]),
    ]:
        for k in METRICS:
            ref = checkref.loc[(label, k)]
            check(len(v) == ref.n, "Reference sample")
            np.testing.assert_allclose(
                [v[k].mean(), v[k].std()],
                [ref["mean"], ref["mean"] * np.sqrt(len(v)) / ref.t],
                atol=1e-9,
            )
    for tag, t in [
        ("train_ACT", f.source == "ACT"),
        ("train_ICT", f.source == "ICT"),
        ("final_pair", f.pair == 34),
        ("omit_final", f.pair != 34),
    ]:
        z[tag] = avg(f[t]).D
    return b, z


def joint(y, g, x, perm, boot):
    """Permute outcome within order, preserving the paired predictors."""
    x = standard(x)
    residual = within(y, g)
    reduced = fit(y, g)
    beta, half, errors, deleted = fit(y, g, x)
    design = np.column_stack([within(v, g) for v in x.T])
    q = np.linalg.qr(design, mode="reduced")[0]
    ss = np.sum((residual @ q) ** 2)
    null = np.sum((residual[perm] @ q) ** 2, axis=1)
    p = (1 + np.count_nonzero(null >= ss - 1e-12)) / (1 + len(null))
    sst = np.sum((y - y.mean()) ** 2)
    rss = residual @ residual
    only = fit(y, x)
    only_r2 = 1 - np.sum((y - y.mean() - x @ only[0][1:]) ** 2) / sst
    result = dict(
        n=len(y),
        behavior_only_r2=only_r2,
        behavior_only_p=f_dist.sf(
            only_r2 / (1 - only_r2) * (len(y) - 3) / 2, 2, len(y) - 3
        ),
        order_r2=1 - rss / sst,
        total_r2=1 - (rss - ss) / sst,
        added_r2=ss / sst,
        partial_r2=ss / rss,
        perm_p=p,
        loo_order_rmse=np.mean(reduced[2] ** 2) ** 0.5,
        loo_joint_rmse=np.mean(errors**2) ** 0.5,
        loo_relative_gain=1 - (errors @ errors) / (reduced[2] @ reduced[2]),
        **attenuation(y, g, x, boot),
    )
    for j, k in enumerate(["quiz", "wtp"], 2):
        result.update(
            {
                k: beta[j],
                k + "_low": beta[j] - half[j],
                k + "_high": beta[j] + half[j],
                k + "_loo_min": deleted[j].min(),
                k + "_loo_max": deleted[j].max(),
            }
        )
    return result


def policy_ceilings(bank):
    """Best fixed side and best lookup of a deck by ordered pair, ignoring letters."""
    left, right, key = (bank[k] for k in ("left_deck", "right_deck", "correct_deck"))
    check(
        len(bank) == 12
        and left.ne(right).all()
        and (key.eq(left) | key.eq(right)).all(),
        "Invalid quiz key",
    )
    rates = key.eq(left).groupby([left, right]).agg(["sum", "size"])
    best = rates["sum"].where(
        2 * rates["sum"] >= rates["size"], rates["size"] - rates["sum"]
    )
    return max(key.eq(left).mean(), key.eq(right).mean()), best.sum() / len(bank)


def behavior(b, g, bank):
    side, pair = policy_ceilings(bank)
    rows = []
    for k, ref in [
        ("quiz", 0.5),
        ("quiz", side),
        ("quiz", pair),
        ("easy", 0.5),
        ("hard", 0.5),
        ("easy_minus_hard", 0.0),
        ("act_premium", 0.5),
        ("ict_premium", 0.5),
        ("wtp", 0.0),
        ("quiz_first", 0.5),
        ("quiz_last", 0.5),
        ("quiz_gap", 0.0),
    ]:
        a = b[k].to_numpy()
        rows.append(
            dict(
                metric=k,
                sd=a.std(ddof=1),
                flip_p=signflip(a - ref),
                below=int((a < ref).sum()),
                equal=int((a == ref).sum()),
                **infer(a, ref),
                **order_test(a, g),
                ict_first=a[g].mean(),
                act_first=a[~g].mean(),
            )
        )
    checks = []
    for name, u, v in [
        ("quiz_halves", b.quiz_first, b.quiz_last),
        ("wtp_halves", b.wtp_first, b.wtp_last),
        ("quiz_vs_wtp", b.quiz, b.wtp),
    ]:
        r = pearsonr(u, v)
        ci = r.confidence_interval()
        checks.append(
            dict(
                pair=name,
                n=len(b),
                r=r.statistic,
                low=ci.low,
                high=ci.high,
                p=r.pvalue,
                rho=spearmanr(u, v).statistic,
            )
        )
    return rows, checks


def analyze(b, z, bank):
    g = b.ict_first.to_numpy()
    perm = resample(g, 99999)
    boot = resample(g, 10000, True)
    x = b[["quiz", "wtp"]].to_numpy()
    joint_rows = []
    separate = []
    for outcome in z:
        y = z[outcome].to_numpy()
        joint_rows.append(dict(outcome=outcome, **joint(y, g, x, perm, boot)))
        for k in ("quiz", "wtp"):
            a = b[k].to_numpy()
            ci = pearsonr(a, y).confidence_interval()
            separate.append(
                dict(
                    outcome=outcome,
                    predictor=k,
                    raw_low=ci.low,
                    raw_high=ci.high,
                    raw_p=pearsonr(a, y).pvalue,
                    raw_rank=cor(standard(rankdata(a)), standard(rankdata(y))),
                    **association(a, y, g, perm),
                )
            )
    beh, checks = behavior(b, g, bank)
    return dict(
        behavior=beh,
        checks=checks,
        joint=joint_rows,
        individual=separate,
        neural=[dict(outcome=k, **infer(z[k])) for k in z],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "roster", "folds", "reference", "bank", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    b, z = load_inputs(a.root, a.roster, a.folds, a.reference)
    tables = analyze(b, z, tsv(a.bank))
    tables["split_sensitivity"] = list(split_check(a.root, b.index))
    out = a.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    b.join(z, validate="one_to_one").to_csv(out / "private.tsv", sep="\t")
    (out / "aggregate").mkdir()
    for k, values in tables.items():
        d = pd.DataFrame(values)
        check(not {"subject", "person", "id", "path"} & set(d), "Private column")
        d.to_csv(out / "aggregate" / (k + ".tsv"), index=False, sep="\t")


if __name__ == "__main__":
    main()
