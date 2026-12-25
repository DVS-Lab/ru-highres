"""Frequency reversals and trial-level benchmark. No study data needed."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz, block_diag
from scipy.stats import gamma

from geometry import evaluate, operating

BAL = [10] * 4
SKEW = [4, 8, 12, 16]
DISTRIBUTIONS = dict(
    equal=(BAL, BAL),
    mild=(BAL, [7, 9, 11, 13]),
    expected=(BAL, SKEW),
    reverse=(SKEW, BAL),
    both=(SKEW, SKEW),
    extreme=(BAL, [1, 5, 14, 20]),
)


def timing(rng, n, gap):
    onset = np.cumsum(rng.uniform(-0.8, 0.8, n) + gap)
    dt = np.arange(0, onset[-1] + 26, 2)[:, None] - onset
    return gamma.pdf(dt, 6) - gamma.pdf(dt, 16) / 6


def maps(x, labels, est):
    z = np.column_stack([np.ones(len(x)), np.linspace(-1, 1, len(x))])
    x = x - z @ (np.linalg.pinv(z) @ x)
    if est == "single":
        return np.linalg.pinv(x)
    if est == "separate":
        return np.stack(
            [np.linalg.pinv(np.stack([col, x.sum(1) - col], axis=1))[0] for col in x.T]
        )
    c = np.eye(4)[labels]
    if est == "grouped":
        return np.linalg.pinv(x @ c)
    return (c.T / c.sum(0)[:, None]) @ np.linalg.pinv(x)


def benchmark(job):
    # Two stimulus types *within one physical run*, not four levels per game.
    i, ordering, est = job
    rng = np.random.default_rng([261227, 700, i])
    n = 30
    k = 42
    blocks = []
    for _ in range(12):
        label = rng.permutation(np.repeat([0, 1], k))
        ops = []
        for _ in range(n):
            if ordering == "random":
                label = rng.permutation(label)
            if ordering == "blocked":
                label = np.repeat(rng.permutation([0, 1]), k)
            if ordering == "alternating":
                label = np.tile(rng.permutation([0, 1]), k)
            x = timing(rng, 2 * k, 4.03)
            w = maps(x, label, est)[np.argsort(label)]
            ops.append(np.linalg.cholesky(w @ w.T))
        for _ in range(10):
            m = np.stack(ops) @ rng.standard_normal((20, n, 2 * k, 48))
            m -= m.mean(-1, keepdims=True)
            m /= np.linalg.norm(m, axis=-1, keepdims=True)
            a, b = m[..., :k, :].sum(-2), m[..., k:, :].sum(-2)
            wa, wb = [((v * v).sum(-1) - k) / (k * (k - 1)) for v in (a, b)]
            between = (a * b).sum(-1) / k**2
            blocks.append(np.stack([wa - wb, wa - between, wb - between]))
    return [
        dict(ordering=ordering, estimator=est, contrast=c, **operating(v, 0.0))
        for c, v in zip(
            ["G", "A-B", "I-B"], np.concatenate(blocks, axis=1), strict=True
        )
    ]


def covariance(x, labels, est, ar):
    if est == "simple":
        return np.diag(10 / np.bincount(labels))
    w = maps(x, labels, est)
    return w @ toeplitz(ar ** np.arange(len(x))) @ w.T


def design(i, scheme, est, ar, ordering):
    rng = np.random.default_rng([261227, 701])
    result = []
    for _ in range(19):
        blocks = []
        for run in range(2):
            x = timing(rng, 40, 12)
            perms = [rng.permutation(40), rng.permutation(40)]
            ref = np.repeat(np.arange(4), BAL)[perms[0]]
            base = covariance(x, ref, est, ar).trace() / 4
            for game in range(2):
                counts = DISTRIBUTIONS[scheme][game]
                labels = np.repeat(np.arange(4), counts)[
                    perms[game if ordering == "independent" else 0]
                ]
                blocks.append(covariance(x, labels, est, ar) / base)
        result.append(block_diag(blocks[0], blocks[2], blocks[1], blocks[3]))
    return np.stack(result)


def experiment(job):
    i, est, ar, order, scheme = job
    cov = design(i, scheme, est, ar, order)
    run_mat = np.kron(np.eye(4), np.ones((4, 4)))
    rows = []
    for common, extra in product([0.0, 0.7], [0.0, 0.6]):
        # Same independent heterogeneity of levels in both games.
        total = (
            cov
            + common**2 * run_mat
            + extra**2 * np.diag(np.tile([1.6, 1.2, 0.8, 0.4], 4))
        )
        root = np.linalg.cholesky(total)
        rand = np.random.default_rng([261227, 702])
        prediction = evaluate(total).mean(0)
        draws = []
        for _ in range(40):
            x = root @ rand.normal(size=(50, 19, 16, 48))
            x -= x.mean(-1, keepdims=True)
            draws.append(evaluate(x @ x.swapaxes(-1, -2) / 48)[..., :4])
        simulations = np.concatenate(draws)
        for j, k in enumerate(
            ["pooled_D", "pooled_G", "independent_D", "independent_G"]
        ):
            rows.append(
                dict(
                    estimator=est,
                    ar=ar,
                    order=order,
                    distribution=scheme,
                    shared=common,
                    extra=extra,
                    metric=k,
                    prediction=prediction[j],
                    **operating(simulations[:, :, j], 0.0),
                )
            )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = list(
            product(["blocked", "alternating", "random"], ["single", "separate"])
        )
        b = pool.map(benchmark, [(i, *x) for i, x in enumerate(jobs)])
        pd.DataFrame(z for d in b for z in d).to_csv(
            args.out / "mumford.tsv", sep="\t", index=False, mode="x"
        )
        jobs = list(
            product(
                ["grouped", "single_mean"],
                [0.0, 0.5],
                ["matched", "independent"],
                DISTRIBUTIONS,
            )
        )
        jobs.extend(("simple", 0.0, "matched", s) for s in DISTRIBUTIONS)
        data = pool.map(experiment, [(i, *x) for i, x in enumerate(jobs)])
        pd.DataFrame(z for d in data for z in d).to_csv(
            args.out / "frequency.tsv", sep="\t", index=False, mode="x"
        )
