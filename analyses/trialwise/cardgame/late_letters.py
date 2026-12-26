"""Distinguish occurrence of a letter from evidence about a specific deck."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from feedback import check
from late_models import REGIONS, targets, clean, score, difference
from learning_pairs import allocations
from main_context import original
from manuscript_stats import tsv
from study import infer, put
from transfer import A, ICT, KEYS, centered, targets_for, unit


def features(d):
    matches = np.log2(1 + d.groupby(["deck", "outcome"]).cumcount().values)
    scale = np.log2(4 + d.exposure.values)
    surprise = d.surprise_bits.to_numpy()
    np.testing.assert_allclose(scale - matches, surprise, atol=1e-8)
    return d.assign(
        matches=matches,
        scale=scale,
        local=np.log2(1 + d.groupby(["run", "deck", "outcome"]).cumcount()),
        letter=np.log2(1 + d.groupby(["run", "outcome"]).cumcount()),
    )


def person(folder):
    d = features(
        pd.concat([tsv(folder / f"{ICT}_{j}.tsv") for j in [1, 2]], ignore_index=True)
    )
    orig = {}
    maps = {r: {} for r in REGIONS}
    variants = {}
    geometry = []
    with np.load(folder / "regions.npz") as masks:
        for k in KEYS:
            task, j = k
            f = d[d.run == j] if task == ICT else tsv(folder / f"{A}_{j}.tsv")
            y, p = targets_for(f, task)[0]
            q = p[0]
            orig[k] = targets(q, y[:, :2].T)
            x = np.load(folder / f"{task}_{j}_24.npy", mmap_mode="r")
            for r, m in REGIONS.items():
                maps[r][k] = centered(x[:, masks[m]])[None]
            if task != ICT:
                continue
            for tag, z in dict(
                any_letter=[f.letter],
                same_deck=[f.local],
                both=[f.letter, f.local],
                cumulative=[f.matches],
                denominator=[f.scale],
                surprise=[f.surprise_bits],
            ).items():
                variants.setdefault(tag, {})[k] = targets(clean(q, z), y[:, :2].T)
            exact = clean(q, [f.scale])
            np.testing.assert_allclose(
                exact @ f.surprise_bits, -exact @ f.matches, atol=1e-8
            )
            geometry.append(
                dict(
                    run=j,
                    match_S=unit(q @ f.surprise_bits) @ unit(-q @ f.matches),
                    letter_S=unit(q @ f.surprise_bits) @ unit(-q @ f.letter),
                    local_S=unit(q @ f.surprise_bits) @ unit(-q @ f.local),
                )
            )
    results = {}
    for tag, opts in dict(original={}, **variants).items():
        values = np.array([score(maps[r], orig | opts)["T"] for r in REGIONS])
        results[tag] = np.array(
            [values[0, [3, 7]].mean(), values[0].mean() - values[1].mean()]
        )
    return results, geometry


def main():
    w, _, first = original()
    g = (~first).values
    weights = allocations(g)
    with ProcessPoolExecutor(5) as pool:
        scores, geometry = zip(
            *pool.map(person, [w / "cache" / s for s in first.index]), strict=True
        )
    table = {k: np.stack([v[k] for v in scores]) for k in scores[0]}
    prev = tsv(Path(os.environ["O"]) / "export/overlap.tsv")
    for key, alias in [
        ("original", "original"),
        ("same_deck", "ICT_repeat"),
        ("surprise", "remove_S"),
    ]:
        v = prev[
            (prev.spec == alias)
            & (prev.comparison == "level")
            & (prev.which == "all")
            & (prev.region == "VS_minus_AH")
        ]
        np.testing.assert_allclose(table[key][:, 1].mean(), v["mean"].item(), atol=1e-8)
    table.update(
        any_minus_same=table["any_letter"] - table["same_deck"],
        any_minus_both=table["any_letter"] - table["both"],
        same_minus_both=table["same_deck"] - table["both"],
    )
    rows = []
    for k, v in table.items():
        rows.append(
            dict(
                spec=k,
                **difference(v[:, 0], g, weights),
                **{"regional_" + name: a for name, a in infer(v[:, 1]).items()},
            )
        )
    put("letters", rows)
    df = pd.DataFrame(sum(geometry, []))
    check(len(df) == 2 * len(g), "ICT support")
    put(
        "identity",
        [
            dict(run=j, feature=k, **infer(d[k]))
            for j, d in df.groupby("run")
            for k in ["match_S", "letter_S", "local_S"]
        ],
    )
    print("Exact identity and previous results verified", len(g))


if __name__ == "__main__":
    main()
