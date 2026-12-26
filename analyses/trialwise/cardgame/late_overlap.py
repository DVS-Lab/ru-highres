"""Localize repetition overlap in the full four-pair regional comparison."""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from main_context import original
from manuscript_stats import tsv
from late_models import REGIONS, clean, score, targets
from study import put, infer
from transfer import A, ICT, KEYS, targets_for, centered


def person(folder):
    labs = {}
    repeat = {}
    x = {r: {} for r in REGIONS}
    with np.load(folder / "regions.npz") as masks:
        for t, j in KEYS:
            rows = tsv(folder / f"{t}_{j}.tsv")
            y, q = targets_for(rows, t)[0]
            q = q[0]
            rep = np.log1p(rows.groupby(["deck", "outcome"]).cumcount().values)
            base = y[:, :2]
            labs[t, j] = targets(q, base.T)
            repeat[t, j] = targets(clean(q, [rep]), base.T)
            maps = np.load(folder / f"{t}_{j}_24.npy", mmap_mode="r")
            for r, m in REGIONS.items():
                x[r][t, j] = centered(maps[:, masks[m]])[None]
    rows = []
    for name, both in [
        ("original", labs),
        ("repeat", repeat),
        ("ICT_repeat", {k: repeat[k] if k[0] == ICT else labs[k] for k in KEYS}),
        ("ACT_repeat", {k: repeat[k] if k[0] == A else labs[k] for k in KEYS}),
    ]:
        for r in REGIONS:
            values = score(x[r], both)["T"]
            rows.append(
                dict(
                    subject=folder.name,
                    spec=name,
                    roi=r,
                    all=values.mean(),
                    late=values[[3, 7]].mean(),
                )
            )
    return rows


def main():
    w, _, first = original()
    o = Path(os.environ["O"])
    people = first.index
    with ProcessPoolExecutor(5) as pool:
        check = pd.DataFrame(
            sum(pool.map(person, [w / "cache" / s for s in people]), [])
        )
    scores = {}
    for source in ["surprise", "valuation", "habituation"]:
        d = tsv(o / f"{source}_folds.tsv")
        for spec, f in d.groupby("spec"):
            for label, sel in [("all", f), ("late", f[f.pair == 34])]:
                for m, h in sel.groupby("metric"):
                    v = h.groupby(["subject", "roi"]).both.mean().unstack().loc[people]
                    scores[spec, label, m] = v
    for name, d in check.groupby("spec"):
        for label in ["all", "late"]:
            v = d.pivot(index="subject", columns="roi", values=label).loc[people]
            key = name, label, "T"
            if key in scores:
                np.testing.assert_allclose(v, scores[key][v.columns], atol=1e-8)
            scores[key] = v
    rows = []
    for (name, label, m), v in scores.items():
        if m not in ["T", "single"]:
            continue
        for region in ["VS", "AH", "VS_minus_AH"]:

            def value(d):
                return d.VS - d.AH if region == "VS_minus_AH" else d[region]

            meta = dict(region=region, which=label, spec=name, metric=m)
            a = value(v)
            rows.append(dict(**meta, comparison="level", **infer(a)))
            if m == "T" and name != "original":
                rows.append(
                    dict(
                        **meta,
                        comparison="original_minus",
                        **infer(value(scores["original", label, m]) - a),
                    )
                )
            if name == "surprise_unique":
                rows.append(
                    dict(
                        **meta,
                        comparison="surprise_minus",
                        **infer(value(scores["surprise", label, m]) - a),
                    )
                )
    put("overlap", rows)
    print("Full and late stored values reproduced", len(people))


if __name__ == "__main__":
    main()
