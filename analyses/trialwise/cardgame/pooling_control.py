"""Match 3 mm pooling occupancy without respecting local voxel neighborhoods."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import check
from manuscript_stats import interval, tsv
from prepare import js
from quiz_group import flips
from spatial_pooling import OFFSETS, ROIS, pooling
from transfer import KEYS, centered, folds, summaries, targets_for


def shuffled(blocks, ops, rng):
    # A common reassignment preserves task/run alignment. Output columns can
    # remain in cell order: the decoder is invariant to common permutations.
    n = next(iter(blocks.values())).shape[-1]
    idx = [rng.permutation(n) for _ in ops]
    return {
        k: np.stack([op(a[:, ix]) for op, ix in zip(ops, idx, strict=True)])
        for k, a in blocks.items()
    }


def person(job):
    folder, seed = job
    rng = np.random.default_rng([261231, seed])
    labs = {}
    for task, j in KEYS:
        t = tsv(folder / f"{task}_{j}.tsv")
        (y, p), _ = targets_for(t, task)
        labs[task, j] = y[:, :2], p[:2]
    maps = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy", mmap_mode="r") for k in KEYS}
    rows = []
    with np.load(folder / "regions.npz") as data:
        for roi in ROIS:
            mask = data[roi]
            blocks = {k: centered(a[:, mask]) for k, a in maps.items()}
            ops = [pooling(data["xyz"][mask], 3, delta) for delta in OFFSETS]
            draws = []
            spatial = {k: np.stack([op(a) for op in ops]) for k, a in blocks.items()}
            draws.append(summaries(folds(spatial, labs)).mean(0))
            for _ in range(16):
                x = shuffled(blocks, ops, rng)
                draws.append(summaries(folds(x, labs)).mean(0))
            for r, draw in enumerate(draws):
                for direction, (p, u) in zip(["ACT", "ICT", "both"], draw, strict=True):
                    rows.append(
                        dict(
                            subject=folder.name,
                            roi=roi,
                            rep=r,
                            direction=direction,
                            P=p,
                            U=u,
                            T=p - u,
                        )
                    )
    return pd.DataFrame(rows)


def compare(frame, source):
    idx = ["subject", "roi", "direction"]
    frozen = source[
        (source.model == 24)
        & source.roi.isin(ROIS)
        & source.subject.isin(frame.subject)
    ]
    check(frame.subject.nunique() == 19, "Roster")
    metrics = ["P", "U", "T"]
    local = frame[frame.rep == 0].set_index(idx)[metrics].sort_index()
    ref = frozen[frozen.spec == "pooled3_1"].set_index(idx)[metrics].sort_index()
    check(ref.index.equals(local.index) and len(local) == 19 * 4 * 3, "Missing rows")
    np.testing.assert_allclose(local, ref, atol=2e-7)
    random = frame[frame.rep > 0].groupby(idx)[metrics].mean().reset_index()
    full = pd.concat([frozen, random.assign(spec="random")], ignore_index=True)
    groups = {"VS-DS": ("ventral", "dorsal"), "VS-AH": ("ventral", "anterior")}
    summaries_out = {}
    for direction, g in full.groupby("direction"):
        for target in metrics:
            z = g.pivot(index=["subject", "spec"], columns="roi", values=target)
            for name, (a, b) in groups.items():
                w = (z[a] - z[b]).unstack()
                values = {
                    k: w[k] for k in ["primary", "pooled2_1", "pooled3_1", "random"]
                }
                values["native-random"] = w.primary - w.random
                values["random-local"] = w.random - w.pooled3_1
                for penalty in ("0.25", "1", "4"):
                    baseline = "primary" if penalty == "1" else "ridge_" + penalty
                    for width in (2, 3):
                        values[f"native-{width}_{penalty}"] = (
                            w[baseline] - w[f"pooled{width}_{penalty}"]
                        )
                for label, x in values.items():
                    summaries_out[direction, target, name, label] = x.to_numpy()
    data = np.stack(list(summaries_out.values()), axis=1)
    check(np.isfinite(data).all(), "Incomplete contrasts")
    exact = flips(data[:, None, :])[0][0]
    return pd.DataFrame(
        [
            dict(direction=d, metric=t, regions=r, condition=k, exact=p, **interval(v))
            for ((d, t, r, k), v), p in zip(summaries_out.items(), exact, strict=True)
        ]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    people = js(args.cache / "groups.json")["screen19"]
    jobs = [(args.cache / "cache" / s, i) for i, s in enumerate(people)]
    with ProcessPoolExecutor(10) as pool:
        frame = pd.concat(pool.map(person, jobs), ignore_index=True)
    table = compare(frame, tsv(args.cache / "transfer.tsv"))
    args.out.mkdir()
    frame.to_csv(args.out / "draws.tsv", sep="\t", index=False, mode="x")
    table.to_csv(args.out / "paired.tsv", sep="\t", index=False, mode="x")
    print(
        "Matched original 3 mm scores for all four ROIs and",
        len(people),
        "participants.",
    )


if __name__ == "__main__":
    main()
