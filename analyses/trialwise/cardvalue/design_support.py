"""Quantify design support before scoring any monetary transfer."""

from itertools import combinations
import numpy as np
import pandas as pd
from archive_bins import programmed
from bonus_value import LETTERS, comparisons
from value_data import CARD, save, slopes
from cohorts import groups
from study import A, ICT, put
from searchlight import label_set
from manuscript_stats import tsv
from value_targets import projector, target, targets


def describe(v):
    a = v - v.mean()
    q = np.percentile(v, [0, 10, 25, 50, 75, 90, 100])
    e = np.sort(a * a)[::-1]
    if e.sum() > 1e-15:
        e /= e.sum()
    else:
        e[:] = np.nan
    return dict(
        zip(["min", "p10", "q1", "median", "q3", "p90", "max"], q),
        sd=v.std(),
        span=np.ptp(v),
        ties=len(v) - len(np.unique(v.round(10))),
        max_share=e[0],
        top3=e[:3].sum(),
    )


def audit(d, task):
    key = (
        ["points"]
        if task == A
        else ["shift_pp", "surprise_bits", "programmed", "p_prior"]
    )
    _, ps, _ = label_set(d, task, key)
    for k, p in zip(targets(task)[: len(ps)], ps, strict=True):
        np.testing.assert_allclose(projector(d, k), p, atol=1e-8)
        np.testing.assert_allclose(p, ps[0], atol=1e-8)
    terms = targets(task) + ([] if task == A else ["count", "rank", "experienced"])
    for k in terms:
        v = target(d, k)
        for mode in (
            ["adjusted", "no_exposure", "no_exposure_count", "adjusted_count"]
            if k == "S"
            else ["adjusted"]
        ):
            p = projector(d, k, mode)
            z = p @ v
            ss = np.sum((v - v.mean()) ** 2)
            frac = (z @ z) / ss if ss > 1e-12 else np.nan
            yield dict(
                term=k,
                mode=mode,
                n=len(d),
                df=round(np.trace(p)) - 1,
                retained=frac,
                available=bool(frac > 1e-6 and np.trace(p) >= 4.9999),
                **describe(v),
                **{"res_" + a: b for a, b in describe(z).items()},
            )


def opportunity(d):
    c = np.ones((3, 4), int)
    old = np.zeros(12)
    records = []
    for r in d.itertuples():
        c[int(r.deck) - 1, LETTERS.index(r.outcome)] += 1
        new = comparisons(c) - 0.5
        new[np.abs(new) < 1e-12] = 0
        records.append(
            dict(
                run=r.run,
                flip=(old * new < 0).any(),
                resolve=((old == 0) & (new != 0)).any(),
                revision=r.shift_pp,
            )
        )
        old = new
    key = np.array(
        [
            np.sign(programmed(i, k) - programmed(j, k))
            for i, j in combinations((1, 2, 3), 2)
            for k in LETTERS
        ]
    )
    return records, old * key


def main():
    data = tsv(CARD / "trials.tsv")
    rows = []
    corr = []
    by = []
    facts = []
    quiz = []
    for s in groups()["main"]:
        d = data[data.subject == s]
        obs, key = opportunity(d[d.task == ICT])
        quiz.extend(
            dict(subject=s, item=j + 1, margin=x, wrong=x < 0, tie=x == 0)
            for j, x in enumerate(key)
        )
        for (task, j), r in d.groupby(["task", "run"]):
            base = dict(subject=s, task=task, run=j)
            rows.extend(dict(**base, **x) for x in audit(r, task))
            for scope, g in [
                ("all", r),
                ("early", r[r.trial <= 20]),
                ("late", r[r.trial > 20]),
            ] + [(f"deck{int(i)}", v) for i, v in r.groupby("deck")]:
                if not len(g):
                    continue
                for k in ["points"] if task == A else ["U", "P", "Q", "S", "C"]:
                    x = target(g, k)
                    lev = np.arange(1, 5) / (1 if k == "points" else 10)
                    counts = (
                        {f"n{a + 1}": sum(np.isclose(x, b)) for a, b in enumerate(lev)}
                        if k in ["points", "P"]
                        else {}
                    )
                    by.append(
                        dict(
                            **base,
                            scope=scope,
                            term=k,
                            n=len(g),
                            **describe(x),
                            **counts,
                        )
                    )
            if task == A:
                continue
            terms = ["P", "Q", "S", "U", "C", "count", "rank", "experienced"]
            mat = np.column_stack([target(r, k) for k in terms])
            for mode in ("raw", "adjusted"):
                z = projector(r, "U", mode) @ mat
                mat_r = np.corrcoef(z, rowvar=False)
                for a, b in combinations(range(len(terms)), 2):
                    corr.append(
                        dict(
                            **base,
                            mode=mode,
                            left=terms[a],
                            right=terms[b],
                            r=mat_r[a, b],
                        )
                    )
            p, q = mat[:, :2].T
            a, b = np.triu_indices(len(p), 1)
            discord = (p[a] - p[b]) * (q[a] - q[b])
            items = pd.DataFrame(obs).query("run==@j")
            u = np.sort(items.revision)[::-1]
            facts.append(
                dict(
                    **base,
                    flips=items.flip.mean(),
                    resolve=items.resolve.mean(),
                    reversed=sum(discord < 0),
                    comparable=sum(discord != 0),
                    pairs=len(a),
                    top3_mass=u[:3].sum() / u.sum(),
                    half_mass_n=np.searchsorted(u.cumsum(), u.sum() / 2) + 1,
                )
            )
    for name, table in [
        ("design_person", rows),
        ("partitions", by),
        ("relations", corr),
        ("priorities", facts),
        ("items", quiz),
    ]:
        save(name, table)

    def center(table, keys, cols):
        result = []
        for sample in ("main", "paired"):
            tmp = pd.DataFrame(table)
            t = tmp[tmp.subject.isin(groups()[sample])]
            for labels, z in t.groupby(keys):
                for col in cols:
                    v = z[col].dropna().to_numpy(float)
                    if len(v):
                        result.append(
                            dict(
                                sample=sample,
                                **dict(
                                    zip(
                                        keys if isinstance(keys, list) else [keys],
                                        np.atleast_1d(labels),
                                    )
                                ),
                                metric=col,
                                n=len(v),
                                mean=v.mean(),
                                median=np.median(v),
                                min=min(v),
                                max=max(v),
                                total=sum(v),
                            )
                        )
        return result

    put(
        "support",
        center(
            rows,
            ["term", "mode"],
            [
                "sd",
                "retained",
                "res_sd",
                "res_top3",
                "res_max_share",
                "ties",
                "df",
                "available",
                "span",
            ],
        ),
    )
    put("history_pairs", center(corr, ["mode", "left", "right"], ["r"]))
    put("question_evidence", center(quiz, "item", ["margin", "wrong", "tie"]))
    put(
        "available_draws",
        center(
            facts,
            "run",
            [
                "flips",
                "resolve",
                "reversed",
                "comparable",
                "pairs",
                "top3_mass",
                "half_mass_n",
            ],
        ),
    )
    put(
        "distributions",
        center(
            by, ["scope", "term", "run"], ["median", "sd", "n", "n1", "n2", "n3", "n4"]
        ),
    )
    vifs = []
    counts = []
    for sample in ("main", "paired"):
        for k, z in slopes(sample).groupby("target"):
            vifs.append(
                dict(
                    sample=sample,
                    term=k,
                    median=z.vif.median(),
                    min=z.vif.min(),
                    max=z.vif.max(),
                    n=len(z),
                )
            )
        p = data[(data.task == ICT) & data.subject.isin(groups()[sample])].programmed
        counts.append(
            dict(
                sample=sample,
                n=len(p),
                entropy=-np.dot([0.1, 0.2, 0.3, 0.4], np.log2([0.1, 0.2, 0.3, 0.4])),
                sd=(-np.log2(p)).std(),
                **{f"n{i}": sum(p == i / 10) for i in range(1, 5)},
            )
        )
    put("whitened_vif", vifs)
    put("draw_counts", counts)
    print("Design complete", len(rows))


if __name__ == "__main__":
    main()
