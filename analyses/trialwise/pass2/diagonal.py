"""Precision, pattern energy and ordinal similarity under identical regional signals."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd

from consistency import levels, weight
from geometry import operating, moments, directions, evaluate
from manuscript_stats import interval
from prepare import js
from recovery import expectation, fixed_gls
from simulate_rsa import phases
from recovery import project
from transfer import KEYS, ROIS

TREND = np.arange(4) - 1.5
LEVEL = np.tile(np.arange(4), 4)
SPECS = [("noise", 0.0)] + [
    (s, m) for s in ["common", "distinct", "graded"] for m in [0.25, 0.5, 1.0, 2.0]
]
METHODS = ["diagonal_r", "cv_energy", "corrected_energy", "G", "pooled_G"]
W = Path(os.environ["W"])


def measure(g, noise):
    var = np.diagonal(g, axis1=-2, axis2=-1)
    cross = np.diagonal(g, offset=4, axis1=-2, axis2=-1)[
        ..., [0, 1, 2, 3, 8, 9, 10, 11]
    ]
    prod = var[..., :12] * var[..., 4:]
    r = cross / np.sqrt(prod[..., [0, 1, 2, 3, 8, 9, 10, 11]])
    centered = r.reshape(*r.shape[:-1], 2, 4)
    centered = centered - centered.mean(-1, keepdims=True)
    trend = (centered @ TREND) / np.maximum(
        np.linalg.norm(centered, axis=-1) * np.sqrt(5), 1e-14
    )
    energy = cross.reshape(*r.shape[:-1], 2, 4) @ TREND / 5
    # Known-error method of moments, not a fitted maximum likelihood PCM.
    corrected = (var - noise).reshape(*var.shape[:-1], 2, 2, 4).mean(-2) @ TREND / 5
    scores = evaluate(g)
    return np.concatenate([trend, energy, corrected, scores[..., [3, 1]]], axis=-1)


def model(s, scale):
    basis = np.eye(9)[np.zeros(16, int) if s == "common" else LEVEL]
    if s == "graded":
        basis *= np.sqrt(1 + 0.4 * TREND[LEVEL, None])
    return basis * scale


def experiment(job):
    i, sub = job
    folder = W / "cache" / sub
    dest = W / "diagonal" / f"{i}.npz"
    if dest.exists():
        return
    grid = np.load(folder / "regions.npz")
    labels = levels(folder)
    rand = np.random.default_rng([261227, 51, i])
    allmaps = list(weight(labels, rand))
    matched = list(weight(labels, rand, True))
    metrics = []
    obs = []
    var = []
    for roi in ROIS:
        mask = grid[roi]
        basis = directions(rand, int(mask.sum()))
        rng = np.random.default_rng([261227, 52, i])
        design = []
        for j, (t, k) in enumerate(KEYS):
            f = np.load(folder / f"{t}_{k}_fit.npz")
            w, e, _, _, _ = fixed_gls(f["x"], f["y"][:, mask].astype(float))
            z = np.vstack([allmaps[j], matched[j]]) @ w[: len(labels[j])]
            x = (
                np.vstack([allmaps[j], matched[j]])
                @ np.load(folder / f"{t}_{k}_24.npy")[:, mask]
            )
            design.append((z, e, np.diag(expectation(z, e)), x))
        noise = (
            np.stack([c for z, e, c, x in design], axis=0)
            .reshape(4, 2, 4)
            .transpose(1, 0, 2)
            .reshape(2, 16)
        )
        var.append(noise)
        x = (
            np.stack([x for z, e, c, x in design])
            .reshape(4, 2, 4, -1)
            .transpose(1, 0, 2, 3)
            .reshape(2, 16, -1)
        )
        obs.append(measure(moments(x, basis)[0], noise))
        blocks = []
        for _ in range(50):
            x = np.stack(
                [project(z, e, phases(rng, 40, len(e))) for z, e, c, _ in design],
                axis=1,
            )
            x = (
                x.reshape(40, 4, 2, 4, -1)
                .transpose(0, 2, 1, 3, 4)
                .reshape(40, 2, 16, -1)
            )
            gram, cross = moments(x, basis)
            vals = []
            for spec, a in SPECS:
                m = model(spec, a)
                mix = cross @ m.T
                vals.append(measure(gram + mix + mix.swapaxes(-1, -2) + m @ m.T, noise))
            blocks.append(np.stack(vals))
        metrics.append(np.concatenate(blocks, axis=1))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, sim=metrics, observed=obs, variance=var)
    tmp.replace(dest)


def main():
    people = js(W / "groups.json")["screen19"]
    out = W / "export"
    (W / "diagonal").mkdir(exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        for j, _ in enumerate(pool.map(experiment, enumerate(people))):
            print("done", j, flush=True)
    files = [np.load(W / "diagonal" / f"{i}.npz") for i in range(len(people))]
    rows = []
    actual = []
    variances = []
    endpoints = [(k, t) for k in METHODS[:3] for t in ("ACT", "ICT")] + [
        (k, "G") for k in METHODS[3:]
    ]
    for idx, r in enumerate(ROIS):
        v = (
            np.stack([f["variance"][idx] for f in files])
            .reshape(19, 2, 2, 2, 4)
            .mean(3)
        )
        for (j, t, k), x in np.ndenumerate(v.mean(0)):
            variances.append(
                dict(
                    roi=r,
                    rule=["all", "matched"][j],
                    game=["ACT", "ICT"][t],
                    level=k + 1,
                    variance=x,
                )
            )
    for key in ("sim", "observed"):
        z = np.stack([f[key] for f in files], axis=-1)
        delta = [
            z[ROIS.index(x)] - z[ROIS.index(y)]
            for x, y in [
                ("dorsal", "ventral"),
                ("ventral", "anterior"),
                ("anterior", "posterior"),
            ]
        ]
        for r, d in zip([*ROIS, "DS-VS", "VS-AH", "AH-PH"], [*z, *delta], strict=True):
            for h, rule in enumerate(["all", "matched"]):
                for k, (metric, game) in enumerate(endpoints):
                    info = dict(roi=r, rule=rule, metric=metric, game=game)
                    if key == "observed":
                        actual.append(dict(**info, **interval(d[h, k])))
                        continue
                    for j, (name, a) in enumerate(SPECS):
                        truth = 0.0
                        if name == "graded" and r in ROIS and game != "G":
                            truth = 1.0 if k < 2 else 0.4 * a * a
                        row = operating(d[j, :, h, k], truth)
                        # Constant noiseless diagonal has undefined Pearson trend.
                        if k < 2:
                            row["coverage"] = row["truth"] = row["bias"] = np.nan
                            row["wrong_sign"] = (
                                np.mean(d[j, :, h, k].mean(1) < 0) if truth else np.nan
                            )
                        rows.append(dict(**info, signal=name, psc=a, **row))
    for name, table in [
        ("diagonal", rows),
        ("diagonal_actual", actual),
        ("error_variance", variances),
    ]:
        pd.DataFrame(table).to_csv(out / (name + ".tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
