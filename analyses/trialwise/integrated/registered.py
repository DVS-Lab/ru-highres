"""Registration crosswalk: independent spatial patterns and separate historical checks."""

import numpy as np
import pandas as pd
from scipy.stats import f as fdist, rankdata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
from summaries import save, estimate, holm, paired_anchor
from cohorts import frame, groups
from study import roots, KEYS, A
from manuscript_stats import tsv
from consistency import weight
from transfer import centered, folds, targets_for, summaries
from review_rsa import matrices

REG = ["ventral", "dorsal", "anterior", "posterior"]
TRI = np.triu_indices(8, 1)
HYP = [
    ("str", "hip", "A", "I"),
    ("ventral", "dorsal", "both", "I"),
    ("anterior", "posterior", "both", "I"),
]


def models():
    a = np.zeros((8, 8))
    a[:4, :4] = 1
    b = a[::-1, ::-1]
    return {k: m[TRI] for k, m in zip(["A", "I", "both"], [a, b, a + b])}


def metrics(u):
    pair = matrices(u[:2], u[2:])
    m = pair["independent"]
    v = (m + m.T) / 2
    base = v[:4, 4:].mean()
    q = {"between": base}
    for j, k in enumerate(["A", "I"]):
        a = v[4 * j : 4 * j + 4, 4 * j : 4 * j + 4]
        off = a[~np.eye(4, dtype=bool)].mean()
        q.update(
            {
                k: off,
                "B-" + k: base - off,
                "trend" + k: np.corrcoef(a.diagonal(), np.arange(4))[0, 1],
                "specific" + k: a.diagonal().mean() - off,
            }
        )
    q["Q1"] = q["A"] - q["I"]
    q["trend_diff"] = q["trendA"] - q["trendI"]
    q["pooled"] = (
        pair["pooled"][:4, :4][~np.eye(4, dtype=bool)].mean()
        - pair["pooled"][4:, 4:][~np.eye(4, dtype=bool)].mean()
    )
    for code, templ in models().items():
        q["rho" + code] = np.corrcoef(rankdata(v[TRI]), templ)[0, 1]
        q["r" + code] = np.corrcoef(v[TRI], templ)[0, 1]
    for i, stage in enumerate(["first", "second"]):
        cross = np.corrcoef(np.vstack([u[i], u[i + 2]]))[:4, 4:]
        pred = np.fliplr(np.eye(4)) - np.eye(4)
        q["h4" + stage] = (cross * pred).sum() / 4
        q["h4r" + stage] = np.corrcoef(pred.ravel(), cross.ravel())[0, 1]
    for k in ("h4", "h4r"):
        q[k + "change"] = q[k + "second"] - q[k + "first"]
    return q


def anova(y):
    n, k = y.shape
    u = y - y.mean(1, keepdims=True)
    v = np.cov(u.T)
    eps = np.trace(v) ** 2 / ((k - 1) * np.sum(v * v))
    ratio = n * np.square(u.mean(0)).sum() / np.trace(v)
    d1 = eps * (k - 1)
    d2 = d1 * (n - 1)
    return dict(
        n=n,
        F=ratio,
        eps=eps,
        df1=d1,
        df2=d2,
        p=fdist.sf(ratio, d1, d2),
        eta2=ratio / (ratio + n - 1),
    )


def worker(s):
    o, w, _, _ = roots()
    f = w / "cache" / s
    tables = {k: frame(f, *k) for k in KEYS}
    lab = {k: targets_for(z, k[0])[0] for k, z in tables.items()}
    out = []
    transfer = []
    for variant, path in (("original", f), ("tertiles", o / "thirds" / s)):
        masks = np.load(path / "regions.npz")
        suffix = "_24" if variant == "original" else ""
        x = [np.load(path / f"{t}_{i}{suffix}.npy") for t, i in KEYS]
        regions = REG if variant == "original" else REG[2:]
        for roi in regions:
            values = {key: centered(m[:, masks[roi]])[None] for key, m in zip(KEYS, x)}
            z = summaries(folds(values, lab))[0, 2]
            transfer.append(
                dict(
                    subject=s,
                    region=roi,
                    variant=variant,
                    P=z[0],
                    U=z[1],
                    T=z[0] - z[1],
                    strict=z[6] - z[7],
                )
            )
        for kind in ("identity", "count_rank", "programmed"):
            levels = []
            for (t, i), d in tables.items():
                if t == A or kind == "programmed":
                    a = d.level.to_numpy()
                elif kind == "identity":
                    a = np.array(["DKXZ".index(letter) + 1 for letter in d.outcome])
                else:
                    a = d.legacy_level.to_numpy()
                levels.append(a)
            u = np.stack([b @ a for a, b in zip(x, weight(levels, None))])
            for r in [*regions, "hip"] + (["str"] if variant == "original" else []):
                mask = (
                    masks["anterior"] | masks["posterior"]
                    if r == "hip"
                    else masks["dorsal"] | masks["ventral"]
                    if r == "str"
                    else masks[r]
                )
                out.append(
                    dict(
                        subject=s,
                        region=r,
                        coding=kind,
                        variant=variant,
                        **metrics(u[:, :, mask]),
                    )
                )
    return out, transfer


def report(d):
    allrows = []
    omni = []
    for (variant, kind), data in d.groupby(["variant", "coding"]):
        block = data.pivot(
            index="subject", columns="region", values=data.columns[4:].tolist()
        )
        # Same VS and DS in the comparison using extreme hippocampal thirds.
        if variant == "tertiles":
            fixed = d[
                (d.variant == "original")
                & (d.coding == kind)
                & d.region.isin(["str", "ventral", "dorsal"])
            ]
            block = pd.concat(
                [
                    block,
                    fixed.pivot(
                        index="subject",
                        columns="region",
                        values=data.columns[4:].tolist(),
                    ),
                ],
                axis=1,
            )

        def add(q, reg, term, v, family="", variant=variant, kind=kind):
            if len(v) != 19:
                raise ValueError("Pairing")
            allrows.append(
                dict(
                    mask=variant,
                    coding=kind,
                    hypothesis=q,
                    roi=reg,
                    term=term,
                    family=family,
                    **estimate(v),
                )
            )

        for mode in ("rho", "r"):
            for j, (a, b, ma, mb) in enumerate(HYP, 1):
                for roi, model in [(a, ma), (b, mb)]:
                    add(
                        "H" + str(j),
                        roi,
                        mode + model,
                        block[mode + model][roi],
                        mode + "6",
                    )
                diff = block[mode + ma] - block[mode + mb]
                add(
                    "H" + str(j),
                    a + "-" + b,
                    mode + " preference",
                    diff[a] - diff[b],
                    mode + "3",
                )
        for r in REG:
            for stage in ("first", "second", "change"):
                if kind != "identity":
                    for h in ["h4", "h4r"]:
                        add("H4", r, h + stage, block[h + stage][r], h + stage)
                    add("H4", r, "reverse" + stage, -block["h4" + stage][r])
            for term in (
                "A",
                "I",
                "between",
                "Q1",
                "pooled",
                "B-A",
                "B-I",
                "trendA",
                "trendI",
                "trend_diff",
                "specificA",
                "specificI",
            ):
                q = (
                    "Q2"
                    if term.startswith("B-")
                    else "Q3"
                    if term.startswith("trend")
                    else "Q4proxy"
                    if term.startswith("specific")
                    else "Q1"
                )
                add(
                    q,
                    r,
                    term,
                    block[term][r],
                    "Q1"
                    if term == "Q1"
                    else "Q3"
                    if term in ["trendA", "trendI"]
                    else "",
                )
        for term in ("B-A", "B-I", "Q1"):
            y = block[term][REG].to_numpy()
            omni.append(dict(mask=variant, coding=kind, term=term, **anova(y)))
            add(
                "omnibus_followup", "str-hip", term, y[:, :2].mean(1) - y[:, 2:].mean(1)
            )
        for k in ["A", "I"]:
            add("Q4proxy", "AH-PH", k, block[k].anterior - block[k].posterior)
            v = block["specific" + k]
            add("Q4proxy", "PH-AH", "specific" + k, v.posterior - v.anterior)
    a = pd.DataFrame(allrows)
    a["adjusted"] = (
        a[a.family != ""]
        .groupby(["mask", "coding", "family"])
        .p.transform(lambda p: holm(p))
    )
    save("registered", a)
    save("omnibus", omni)


def main():
    o, w, _, _ = roots()
    with ProcessPoolExecutor(6) as pool:
        a, b = zip(*pool.map(worker, groups()["main"]))
    d = pd.DataFrame(sum(a, []))
    d.to_csv(o / "private_registered.tsv", sep="\t", index=False)
    org = d.query("variant=='original' and region in @REG and coding!='identity'")
    z = tsv(w / "rsa.tsv").query("terms==24")
    q = org.merge(
        z,
        left_on=["subject", "region", "coding"],
        right_on=["subject", "roi", "model"],
        validate="one_to_one",
    )
    assert len(q) == 152
    for x, y in [
        ("Q1", "independent_difference"),
        ("trendA", "diagonal_trend_affective"),
        ("trendI", "diagonal_trend_informative"),
        ("pooled", "pooled_difference"),
    ]:
        np.testing.assert_allclose(q[x], q[y], atol=1e-7)
    old = tsv(Path(os.environ["PRIOR"]) / "ordered.tsv")
    for i, k in enumerate(["first", "second"], 1):
        v = org.query("coding=='programmed'").merge(
            old[old.run == i],
            left_on=["subject", "region"],
            right_on=["subject", "roi"],
            validate="one_to_one",
        )
        assert len(v) == 76
        np.testing.assert_allclose(v["h4" + k], v.full, atol=1e-7)
    report(d)
    b = pd.DataFrame(sum(b, []))
    out = []
    anchor = b[b.region == "ventral"].set_index("subject", verify_integrity=True)
    for k, v in b.groupby("variant"):
        w = v.pivot(index="subject", columns="region", values=["P", "U", "T", "strict"])
        for col in ["P", "U", "T", "strict"]:
            x = w[col].copy()
            vs = anchor.loc[x.index, col]
            if k == "original":
                np.testing.assert_allclose(vs, x.ventral)
                x["VS-DS"] = vs - x.dorsal
            x["VS-AH"] = paired_anchor(anchor, x, col)
            x["PH-AH"] = x.posterior - x.anterior
            for j, y in x.items():
                out.append(dict(mask=k, roi=j, term=col, **estimate(y, flip=True)))
    save("mask_transfer", out)
    print("152 independent and 152 H4 cells verified")


if __name__ == "__main__":
    main()
