"""Test whether cross-game alignment also generalizes within games."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from feedback import check
from manuscript_stats import holm, interval, tsv
from prepare import js
from transfer import A, ICT, KEYS, REGS, centered, folds, targets_for, unit

FOCAL = ("ventral", "anterior")
PAIRS = tuple(product((1, 2), repeat=2))


def paired(raw):
    """Combine the two train directions for the SAME physical run pair."""
    a, b = raw.reshape(2, 2, 2, -1)
    return (a + b.swapaxes(0, 1)) / 2


def score_maps(x, labs):
    # All prediction directions are held-run associations, not new samples.
    z = paired(folds(x, labs)[0])
    act, ict = folds(x, labs, within=True)
    results = {"ACT": act.item(), "P": ict[0, 0], "U": ict[0, 1], "Z": ict[0, 2]}
    maps = {}
    for key in KEYS:
        label = labs[key][0][:, 0 if key[0] == A else 2]
        maps[key] = unit(label @ x[key][0])
    for task, target in ((A, "ACT"), (ICT, "Z")):
        results["cos_" + target] = maps[task, 1] @ maps[task, 2]
    for i, j in PAIRS:
        p, u, axis = z[i - 1, j - 1]
        for key, value in dict(
            T=p - u, prob=p, shift=u, cross=axis, cos_cross=maps[A, i] @ maps[ICT, j]
        ).items():
            results[f"{key}{i}{j}"] = value
    return results


def person(folder):
    labs = {}
    for key in KEYS:
        task, i = key
        df = tsv(folder / f"{task}_{i}.tsv")
        (y, q), _ = targets_for(df, task)
        labs[key] = y[:, :3], q[:3]
    patterns = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy") for k in KEYS}
    with np.load(folder / "regions.npz") as masks:
        return {
            roi: score_maps(
                {k: centered(v[:, masks[roi]])[None] for k, v in patterns.items()}, labs
            )
            for roi in REGS
        }


def breakdown(rows):
    v, a = (pd.DataFrame([x[r] for x in rows]) for r in FOCAL)
    out = {}
    for r in REGS:
        table = pd.DataFrame([x[r] for x in rows])
        for m in ("ACT", "P", "U", "Z", "cos_ACT", "cos_Z"):
            out[r + "_" + m] = table[m]
        for m in ("prob", "shift", "cross", "cos_cross", "T"):
            out[r + "_" + m] = table[[f"{m}{i}{j}" for i, j in PAIRS]].mean(axis=1)
    for m in ("T", "cross", "cos_cross"):
        sign_scale = 1 if m == "T" else 2
        names = [f"{m}{i}{j}" for i, j in PAIRS]
        difference = (v[names] - a[names]) / sign_scale
        out.update(dict(difference.items()))
        out[m] = difference.mean(axis=1)
        out[m + "_same"] = difference.iloc[:, [0, 3]].mean(axis=1)
        out[m + "_opposite"] = difference.iloc[:, [1, 2]].mean(axis=1)
        out[m + "_change"] = out[m + "_same"] - out[m + "_opposite"]
        if m != "T":
            k = m.removesuffix("cross")
            within = (v[k + "ACT"] + v[k + "Z"] + a[k + "ACT"] + a[k + "Z"]) / 4
            out[k + "within"] = within
            out[k + "gap"] = within - out[m]
            out[k + "gap_opposite"] = within - out[m + "_opposite"]
            out[k + "shared_opposite"] = (within + out[m + "_opposite"]) / 2
    table = pd.DataFrame(out)
    stats = pd.DataFrame(
        [dict(metric=m, se=x.sem(), **interval(x)) for m, x in table.items()]
    )
    return table, stats


def scenario_results(cross, within, observed):
    """Groups x participants; within adds a middle axis of six tests."""
    diff = ttest_1samp(cross, 0, axis=-1)
    individual = ttest_1samp(within, 0, axis=-1)
    adjusted = np.stack([holm(p) for p in individual.pvalue])
    positive = (diff.statistic > 0) & (diff.pvalue < 0.05)
    strong = cross.mean(axis=-1) >= observed
    result = dict(
        draws=len(cross),
        mean=cross.mean(),
        within_mean=within.mean(),
        t_detect=positive.sum(),
        as_large=strong.sum(),
    )
    for mode, p in (("raw", individual.pvalue), ("holm", adjusted)):
        zero = ~((p < 0.05) & (individual.statistic > 0)).any(axis=1)
        result[mode + "_none"] = zero.sum()
        result[mode + "_joint"] = (positive & zero).sum()
        result[mode + "_large_joint"] = (strong & zero).sum()
    return result


def replay(root, count, observed):
    # Axis.py writes arrays in scenario order; cross-check against its summaries.
    path = root / "axis-weak"

    def read(suffix):
        return np.stack(
            [np.load(path / f"axis{i}{suffix}.npy") for i in range(count)], axis=-1
        )

    saved, within = read(""), read(".within")
    reference = tsv(root / "export/weak_axis.tsv").query(
        "roi=='ventral-anterior' and metric=='T' and direction=='both'"
    )
    check(len(reference) == len(saved) == len(within), "Missing simulations")
    results = []
    for z, w, row in zip(saved, within, reference.itertuples(), strict=True):
        contrast = z[:, 0, 2, 2] - z[:, 1, 2, 2]
        np.testing.assert_allclose(contrast.mean(), row.mean)
        results.append(
            dict(
                generator=row.model,
                amplitude=row.amplitude,
                **scenario_results(contrast, w.reshape(len(w), 6, count), observed),
            )
        )
    return pd.DataFrame(results)


def main(root, out):
    cohort = js(root / "groups.json")["screen19"]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(person, [root / "cache" / s for s in cohort]))
    data, stats = breakdown(rows)
    previous = (
        tsv(root / "transfer.tsv")
        .query("model==24 and spec=='primary' and direction=='both'")
        .set_index(["roi", "subject"])
    )
    quality = tsv(root / "quality.tsv").set_index(["roi", "subject"])
    for r in REGS:
        for column, key in (
            ("T", "T"),
            ("cross", "common"),
            ("prob", "P"),
            ("shift", "U"),
        ):
            np.testing.assert_allclose(
                data[r + "_" + column], previous.loc[r].loc[cohort, key], atol=1e-7
            )
        for k in ("ACT", "P", "U"):
            np.testing.assert_allclose(
                data[r + "_" + k], quality.loc[r].loc[cohort, "within_" + k], atol=1e-7
            )
    data.to_csv(out / "bridge.tsv", sep="\t", index=False, mode="x")
    stats.to_csv(out / "export/bridge.tsv", sep="\t", index=False, mode="x")
    for name, cols in (
        ("cells", ["ventral_prob", "ventral_shift", "anterior_prob", "anterior_shift"]),
        ("pairs", [f"T{i}{j}" for i, j in PAIRS]),
    ):
        data[cols].cov().to_csv(
            out / f"export/{name}.tsv", sep="\t", index_label="metric", mode="x"
        )
    replay(root, len(rows), data["T"].mean()).to_csv(
        out / "export/paradox.tsv", sep="\t", index=False, mode="x"
    )
    print("Verified within, transfer and simulation identities")


if __name__ == "__main__":
    main(Path(os.environ["W"]), Path(os.environ["OUT"]))
