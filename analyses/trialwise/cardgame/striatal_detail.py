"""Separate ventral and dorsal contributions to spatial sensitivity of transfer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import check
from manuscript_stats import tsv
from prepare import js
from quiz_group import flips, tests
from spatial_pooling import OFFSETS, WIDTHS, pooling
from transfer import A, ICT, KEYS, centered, folds, targets_for

STR = ("ventral", "dorsal")
METRICS = ["P", "U", "T", "U_net", "U_strict"]
PAIRS = ("11", "12", "21", "22")
INDEX = ["subject", "roi", "direction", "scale"]


def orient(fold_scores):
    """Keep ACT run first even when fitting ICT. Do not count directions twice."""
    check(fold_scores.shape[1] == 8, "Expected both directions and four run pairs")
    return fold_scores[:, :4], fold_scores[:, [4, 6, 5, 7]]


def scales(maps, xyz):
    yield "native", {k: a[None] for k, a in maps.items()}
    for width in WIDTHS:
        ops = [pooling(xyz, width, offset) for offset in OFFSETS]
        low = {k: np.stack([op(x) for op in ops]) for k, x in maps.items()}
        yield f"pool{width}", low
        yield f"detail{width}", {k: x[None] - low[k] for k, x in maps.items()}


def participant(folder):
    events = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    labs = {k: targets_for(d, k[0])[0] for k, d in events.items()}
    images = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy", mmap_mode="r") for k in KEYS}
    rows, within = [], []
    with np.load(folder / "regions.npz") as masks:
        for roi in STR:
            mask = masks[roi]
            arrays = {k: centered(v[:, mask]) for k, v in images.items()}
            for scale, blocks in scales(arrays, masks["xyz"][mask]):
                direct = folds(blocks, labs)
                left, right = folds(blocks, labs, within=True)
                check(np.isfinite(direct).all(), "Incomplete transfer")
                meta = dict(subject=folder.name, roi=roi, scale=scale)
                within.append(
                    dict(
                        **meta,
                        points=left.mean(),
                        P=right[:, 0].mean(),
                        U=right[:, 1].mean(),
                        U_strict=right[:, 7].mean(),
                    )
                )
                for direction, scores in zip((A, ICT), orient(direct), strict=True):
                    for grid, pair in product(range(len(scores)), range(4)):
                        p, u, _, _, _, net, _, strict = scores[grid, pair]
                        rows.append(
                            dict(
                                **meta,
                                grid=grid,
                                pair=PAIRS[pair],
                                direction="ACT" if direction == A else "ICT",
                                P=p,
                                U=u,
                                T=p - u,
                                U_net=net,
                                U_strict=strict,
                            )
                        )
    return pd.DataFrame(rows), pd.DataFrame(within)


def effects(vs, ds):
    # For U, the contribution to a negative VS-DS gap is -VS and +DS.
    return np.stack([vs, ds, vs - ds, -vs - ds], axis=1)


def summarize(keys, data):
    """Participants x contrasts x estimands; max over two component regions only."""
    x = np.stack(data, axis=2)
    check(x.shape[:2] == (19, 4) and np.isfinite(x).all(), "Incomplete roster")
    simple, maximum = flips(x[:, :2, :])
    others, _ = flips(x[:, 2:, :])
    t = tests(x.reshape(len(x), -1))
    meta = pd.DataFrame(
        [dict(region=r, **key) for r in ["VS", "DS", "VS-DS", "-VS-DS"] for key in keys]
    )
    t["flip"] = np.vstack([simple, others]).ravel()
    t["max_two"] = np.r_[maximum.ravel(), np.full(2 * len(keys), np.nan)]
    return pd.concat([meta, t], axis=1)


def paired(frame, metrics, contrasts):
    keys, values = [], []
    for direction, g in frame.groupby("direction"):
        for metric in metrics:
            w = g.pivot(index="subject", columns=["roi", "scale"], values=metric)
            for label, a, b in contrasts:
                delta = [w[roi, a] - (w[roi, b] if b else 0) for roi in STR]
                keys.append(dict(direction=direction, metric=metric, comparison=label))
                values.append(effects(*delta))
    return summarize(keys, values)


def verify(main, original, detail, random):
    def indexed(d):
        return d.set_index(INDEX, verify_integrity=True).sort_index()

    old = {"primary": "native", "pooled2_1": "pool2", "pooled3_1": "pool3"}
    base = indexed(
        original[original.spec.isin(old)].assign(scale=lambda d: d.spec.map(old))
    )
    current = indexed(main)
    check(
        len(current) == 19 * 2 * 3 * 5 and len(base) == 19 * 2 * 3 * 3,
        "Missing primary rows",
    )
    np.testing.assert_allclose(
        current.loc[base.index, METRICS], base[METRICS], atol=2e-7, rtol=0
    )
    detail = indexed(
        detail[detail.roi.isin(STR)].assign(
            direction="both",
            scale=lambda d: d.scale.replace(
                {
                    "unpooled": "native",
                    "pooled_2": "pool2",
                    "pooled_3": "pool3",
                    "detail_2": "detail2",
                    "detail_3": "detail3",
                }
            ),
        )
    )
    check(len(detail) == 19 * 2 * 5, "Missing detail rows")
    np.testing.assert_allclose(
        current.loc[detail.index, ["P", "U", "T"]],
        detail[["programmed", "shift_pp", "programmed_minus_shift"]],
        atol=2e-6,
        rtol=0,
    )
    ref = indexed(random[random.rep == 0].assign(scale="pool3"))
    np.testing.assert_allclose(
        current.loc[ref.index, ["P", "U", "T"]], ref[["P", "U", "T"]], atol=2e-7
    )


def sensitivity(main, original, random):
    draws = random[random.rep > 0]
    idx = INDEX[:3]
    check(
        len(draws) == 19 * 2 * 3 * 16 and draws.groupby(idx).rep.nunique().eq(16).all(),
        "Unmatched random controls",
    )
    rand = (
        draws.groupby(idx)[["P", "U", "T"]].mean().reset_index().assign(scale="random")
    )
    old = original.assign(scale=original.spec)
    select = ["ridge_0.25", "ridge_4", "pooled3_0.25", "pooled3_4"]
    result = pd.concat([main, old[old.scale.isin(select)], rand], ignore_index=True)
    return paired(
        result,
        ["P", "U", "T"],
        [
            ("random", "random", None),
            ("random-pool3", "random", "pool3"),
            ("native-random", "native", "random"),
            ("quarter", "ridge_0.25", "pooled3_0.25"),
            ("fourfold", "ridge_4", "pooled3_4"),
        ],
    )


def stability(raw):
    both = (
        raw.groupby(["subject", "roi", "scale", "grid", "pair"])[["P", "U", "T"]]
        .mean()
        .reset_index()
    )
    keys, data = [], []
    for metric in ("U", "T"):
        wide = both.pivot(
            index="subject", columns=["roi", "scale", "grid", "pair"], values=metric
        )
        for scale in ["pool3", "detail3"]:
            by_roi = []
            for roi in STR:
                values = (
                    wide[roi, scale].sort_index(axis=1).to_numpy().reshape(-1, 8, 4)
                )
                if scale == "pool3":
                    values = (
                        wide[roi, "native", 0]
                        .loc[:, list(PAIRS)]
                        .to_numpy()[:, None, :]
                        - values
                    )
                by_roi.append(values)
            vals = effects(*by_roi)
            for label, x in [("pair", vals.mean(2)), ("grid", vals.mean(3))]:
                for i in range(x.shape[-1]):
                    keys.append(
                        dict(
                            metric=metric,
                            comparison="native-pool3" if scale == "pool3" else scale,
                            axis=label,
                            level=PAIRS[i] if label == "pair" else str(i),
                        )
                    )
                    data.append(x[:, :, i])
    return summarize(keys, data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "original", "control", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", type=int, default=10)
    args = cli.parse_args()
    os.umask(0o077)
    people = js(args.cache / "groups.json")["screen19"]
    check(len(set(people)) == len(people) == 19, "Incorrect roster")
    with ProcessPoolExecutor(args.workers) as pool:
        raw, within = zip(
            *pool.map(participant, [args.cache / "cache" / s for s in people]),
            strict=True,
        )
    raw = pd.concat(raw, ignore_index=True)
    within = pd.concat(within, ignore_index=True).assign(direction="within")
    check(len(raw) == 19 * 2 * 33 * 8 and len(within) == 19 * 2 * 5, "Missing fold")
    main = raw.groupby(INDEX)[METRICS].mean().reset_index()
    both = (
        main.groupby(["subject", "roi", "scale"])[METRICS]
        .mean()
        .reset_index()
        .assign(direction="both")
    )
    main = pd.concat([main, both], ignore_index=True)
    original = tsv(args.cache / "transfer.tsv")
    original = original[
        (original.model == 24) & original.roi.isin(STR) & original.subject.isin(people)
    ]
    random = tsv(args.control / "draws.tsv")
    random = random[random.roi.isin(STR)]
    verify(main, original, tsv(args.original / "participants.tsv"), random)
    print(
        "Matched native, pooled, detail and randomized-control references for 19 participants."
    )
    comparisons = [
        (k, k, None) for k in ["native", "pool2", "pool3", "detail2", "detail3"]
    ]
    comparisons += [("native-" + k, "native", k) for k in ["pool2", "pool3"]]
    main_table = paired(main, METRICS, comparisons)
    checks = sensitivity(main, original, random)
    split = stability(raw.sort_values(["roi", "scale", "grid", "pair"]))
    local = paired(within, ["points", "P", "U", "U_strict"], comparisons)
    args.out.mkdir()
    for name, table in [
        ("folds", raw),
        ("participants", main),
        ("within", within),
        ("estimates", main_table),
        ("sensitivity", checks),
        ("stability", split),
        ("within_group", local),
    ]:
        table.to_csv(args.out / (name + ".tsv"), sep="\t", index=False, mode="x")
    print("Completed", len(raw), "directed fold/offset checks. N=19 throughout.")


if __name__ == "__main__":
    main()
