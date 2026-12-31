"""Score ACT points versus the original surprise definition on frozen FILM maps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import check
from manuscript_stats import tsv
from searchlight import label_set
from transfer import ICT, KEYS, centered, folds, targets_for, unit


def paired_targets(rows, task):
    (values, proj), _ = targets_for(rows, task)
    if task != ICT:
        return values, proj
    s, p, _ = label_set(rows, task, ["surprise_bits"])
    np.testing.assert_allclose(proj[0], p[0], atol=1e-9)
    # Same held-out adjustment for surprise as for the other unique components.
    common = values[:, :2]
    unique = p[0] - common @ np.linalg.pinv(common)
    return (
        np.column_stack([values[:, [0, 1, 6, 7]], s, unit(unique @ s[:, 0])]),
        np.concatenate([proj[[0, 1, 6, 7]], p, unique[None]]),
    )


def history_digest(d):
    text = ";".join(f"{int(r.trial)}:{int(r.deck)}:{r.outcome}" for r in d.itertuples())
    return sha256(text.encode("ascii")).hexdigest()


def one(folder):
    labs = {}
    maps = {}
    digests = {}
    for t, j in KEYS:
        d = tsv(folder / f"{t}_{j}.tsv")
        check(d.trial.is_monotonic_increasing and d.trial.is_unique, "Trial order")
        labs[t, j] = paired_targets(d, t)
        maps[t, j] = np.load(folder / f"{t}_{j}_24.npy", mmap_mode="r")
        check(len(d) == len(maps[t, j]), "Unmatched maps")
        if t == ICT:
            digests["history" + str(j)] = history_digest(d)
    rows = []
    with np.load(folder / "regions.npz") as masks:
        for roi in ("ventral", "dorsal", "anterior", "posterior"):
            x = {k: centered(v[:, masks[roi]])[None] for k, v in maps.items()}
            for (src, i, j), score in zip(
                product(["ACT", "ICT"], [1, 2], [1, 2]), folds(x, labs)[0], strict=True
            ):
                rows.append(
                    dict(
                        subject=folder.name,
                        roi=roi,
                        source=src,
                        i=i,
                        j=j,
                        P=score[0],
                        U=score[1],
                        P_strict=score[2],
                        U_strict=score[3],
                        S=score[4],
                        S_strict=score[5],
                        **digests,
                    )
                )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    people = json.loads((args.cache / "groups.json").read_text())["screen19"]
    check(len(set(people)) == len(people) == 19, "Screened roster")
    with ProcessPoolExecutor(4) as pool:
        frames = pool.map(one, [args.cache / "cache" / s for s in people])
        data = pd.DataFrame([row for frame in frames for row in frame])
    ref = tsv(args.cache / "folds.tsv")
    ref = ref[
        (ref.model == 24) & ref.subject.isin(people) & ref.roi.isin(data.roi.unique())
    ]
    cols = ["subject", "roi", "source", "i", "j"]
    matched = data.merge(ref, on=cols, validate="one_to_one", suffixes=("", "_ref"))
    check(len(data) == len(matched) == len(ref) == 19 * 4 * 8, "Incomplete reference")
    np.testing.assert_allclose(
        matched[["P", "U"]], matched[["P_ref", "U_ref"]], atol=1e-8, rtol=0
    )
    check(np.isfinite(data[["S", "S_strict"]]).all().all(), "Surprise transfer invalid")
    data.to_csv(args.output, sep="\t", index=False, mode="x")
    print("Verified directed folds", len(data))


if __name__ == "__main__":
    main()
