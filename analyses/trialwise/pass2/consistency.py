"""Precision controls on the same empirical designs. Compare raw cross-products and Pearson G."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd

from geometry import LEFT, RIGHT, OFF, operating, directions, moments, pattern, evaluate
from information_levels import add_frequency
from manuscript_stats import tsv
from prepare import js
from recovery import fixed_gls
from simulate_rsa import phases, project
from transfer import KEYS, A


def inner_g(g):
    cross = g[..., LEFT[:, None], RIGHT]
    return cross[..., :4, :4][..., OFF].mean(-1) - cross[..., 4:, 4:][..., OFF].mean(-1)


def levels(folder):
    out = []
    for t, i in KEYS:
        df = tsv(folder / f"{t}_{i}.tsv")
        out.append(
            np.asarray(
                df.points if t == A else np.rint(10 * add_frequency(df).programmed)
            )
        )
    return out


def weight(levels, rng, match=False):
    n = min(np.sum(labels == k) for labels in levels for k in range(1, 5))
    for labels in levels:
        w = (np.arange(1, 5)[:, None] == labels[None]).astype(float)
        if match:
            for row in w:
                ids = rng.choice(np.flatnonzero(row), n, replace=False)
                row[:] = 0
                row[ids] = 1
        yield w / w.sum(1, keepdims=True)


def conditions():
    return [("null", 0.0)] + [
        (name, a)
        for name in ("common", "consistency")
        for a in (0.075, 0.10, 0.15, 0.25, 0.5, 1.0)
    ]


def worker(job):
    i, folder = job
    rng = np.random.default_rng([261225, 804, i])
    mask = np.load(folder / "regions.npz")["dorsal"]
    codes = levels(folder)
    design = []
    for (t, j), labels in zip(KEYS, codes, strict=True):
        f = np.load(folder / f"{t}_{j}_fit.npz")
        w, e, _, _, _ = fixed_gls(f["x"], f["y"][:, mask].astype(float))
        design.append((w[: len(labels)], e))
    full = list(weight(codes, rng))
    # Match once per person; never choose on results.
    matched = list(weight(codes, rng, True))
    basis = directions(rng, int(mask.sum()))
    # Fitted residuals are orthogonal to the original regressors; use expected phase energy.
    from recovery import expectation

    denom = np.sqrt(
        np.mean(
            [
                np.diag(expectation(c @ w, e))
                for c, (w, e) in zip(full, design, strict=True)
            ]
        )
    )
    results = []
    for start in range(0, 2000, 50):
        z = [phases(rng, 50, len(e)) for w, e in design]
        both = []
        for spec in [full, matched]:
            x = (
                np.concatenate(
                    [
                        project(c @ w, e, phase)
                        for c, (w, e), phase in zip(spec, design, z, strict=True)
                    ],
                    axis=1,
                )
                / denom
            )
            gram, cross = moments(x, basis)
            rows = []
            for kind, a in conditions():
                m = pattern("common" if not a else kind, 0)
                mix = cross @ m.T
                g = gram + a * (mix + mix.swapaxes(-1, -2)) + a * a * (m @ m.T)
                rows.append(np.stack([evaluate(g)[:, 3], inner_g(g)], axis=1))
            both.append(np.stack(rows))
        results.append(np.stack(both))
    return np.concatenate(results, axis=2)


def main():
    root = Path(os.environ["W"])
    cohort = js(root / "groups.json")["screen19"]
    with ProcessPoolExecutor(12) as pool:
        data = np.stack(
            list(pool.map(worker, enumerate(root / "cache" / s for s in cohort))),
            axis=-1,
        )
    rows = []
    for j, rule in enumerate(("all", "matched")):
        for k, (name, a) in enumerate(conditions()):
            for h, method in enumerate(("r", "inner")):
                truth = (
                    (1.0 if method == "r" else a * a) if name == "consistency" else 0.0
                )
                rows.append(
                    dict(
                        rule=rule,
                        signal=name,
                        size=a,
                        method=method,
                        **operating(data[j, k, :, h], truth),
                    )
                )
    pd.DataFrame(rows).to_csv(root / "export/consistency.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
