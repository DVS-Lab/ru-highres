"""Portable Gram-matrix experiment. No images or project configuration required."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t, gamma

N = 19
SIGNALS = ("common", "game", "consistency", "interaction", "ordered")
STRENGTHS = (0.025, 0.05, 0.075, 0.10, 0.15, 0.25, 0.5, 1.0, 2.0)
METRICS = ("D", "G", "cv_game", "cv_order")
ESTIMATORS = ("pooled", "disjoint")
# Rows are ACT early, ACT late, ICT early, ICT late, four levels apiece.
P = np.kron([[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]], np.eye(4))
LEFT = np.r_[0:4, 8:12]
RIGHT = LEFT + 4
OFF = ~np.eye(4, dtype=bool)
GAME = np.repeat([1.0, -1.0], 4) / 4
ORDER = np.tile(np.array([-3.0, -1.0, 1.0, 3.0]) / 10, 2)


def evaluate(gram):
    """Pearson summaries plus unscaled, spatially centered cross-products per feature."""

    def corr(m):
        sd = np.sqrt(np.maximum(np.diagonal(m, axis1=-2, axis2=-1), 1e-20))
        return m / sd[..., None, :] / sd[..., None]

    def dg(m):
        a = m[..., :4, :4][..., OFF].mean(-1)
        b = m[..., 4:, 4:][..., OFF].mean(-1)
        between = (m[..., :4, 4:].mean((-2, -1)) + m[..., 4:, :4].mean((-2, -1))) / 2
        return [(a + b) / 2 - between, a - b]

    pooled = dg(corr(P @ gram @ P.T))
    independent = dg(corr(gram)[..., LEFT[:, None], RIGHT])
    cross = gram[..., LEFT[:, None], RIGHT]
    return np.stack(
        [*pooled, *independent, GAME @ cross @ GAME, ORDER @ cross @ ORDER], axis=-1
    )


def pattern(kind, region):
    """Identical row norms. The common and ordered templates are shared across games."""
    a = np.repeat([0, 1], 8)
    k = np.arange(16) % 4
    x = np.eye(9)[np.zeros(16, int)]
    if kind == "game":
        x = np.eye(9)[a]
    elif kind in ("consistency", "interaction"):
        # DS has greater ACT consistency, VS reverses it only for interaction.
        x = np.eye(9)[np.where(a == (region if kind == "interaction" else 0), 0, k + 1)]
    elif kind == "ordered":
        z = (k - 1.5) / 2
        x[:, 0] = np.sqrt(1 - z * z)
        x[:, 1] = z
    elif kind != "common":
        raise ValueError(kind)
    return x


def moments(noise, basis):
    """Both noise and orthonormal spatial basis are centered over features."""
    x = noise - noise.mean(-1, keepdims=True)
    return x @ x.swapaxes(-1, -2) / x.shape[-1], x @ basis / x.shape[-1]


def directions(rng, p):
    x = rng.standard_normal((p, 9))
    return np.linalg.qr(x - x.mean(0))[0] * np.sqrt(p)


def inject(gram, cross, region):
    yield "null", 0.0, np.zeros(6), evaluate(gram)
    for kind in SIGNALS:
        model = pattern(kind, region)
        stable = model @ model.T
        mix = cross @ model.T
        mix = mix + mix.swapaxes(-1, -2)
        for size in STRENGTHS:
            truth = evaluate(stable * size**2)
            yield kind, size, truth, evaluate(gram + size * mix + size**2 * stable)


def wilson(k, n):
    p = k / n
    z = 1.95996398454
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half


def operating(y, truth):
    """Draw by person; coverage targets the noiseless effect, not its attenuated mean."""
    n = y.shape[1]
    m = y.mean(1)
    half = t.ppf(0.975, n - 1) * y.std(1, ddof=1) / np.sqrt(n)
    reject = abs(m) > half
    low, high = wilson(reject.sum(), len(m))
    return dict(
        draws=len(m),
        people=n,
        truth=truth,
        mean=m.mean(),
        bias=m.mean() - truth,
        sd=m.std(ddof=1),
        coverage=(abs(m - truth) <= half).mean(),
        reject=reject.mean(),
        mc_low=low,
        mc_high=high,
        first=reject[: len(m) // 2].mean(),
        second=reject[len(m) // 2 :].mean(),
        wrong_sign=(m * truth < 0).mean() if abs(truth) > 1e-10 else np.nan,
    )


def summarize(data, truth, design, pred):
    # data: two regions x conditions x draws x participants x endpoints.
    pairs = [
        ("pooled", "D"),
        ("pooled", "G"),
        ("disjoint", "D"),
        ("disjoint", "G"),
        ("disjoint", "cv_game"),
        ("disjoint", "cv_order"),
    ]
    for j, (kind, size) in enumerate([("null", 0), *product(SIGNALS, STRENGTHS)]):
        for i, roi in enumerate(("DS", "VS", "DS-VS")):
            for k, (method, metric) in enumerate(pairs):
                if i == 2 and metric != "G":
                    continue

                def select(a):
                    return a[i] if i < 2 else a[0] - a[1]

                y = select(data[:, j, ..., k].astype(float))
                val = select(truth[:, j, k])
                if abs(val) < 1e-10:
                    val = 0.0
                yield dict(
                    design=design,
                    signal=kind,
                    size=size,
                    roi=roi,
                    method=method,
                    metric=metric,
                    prediction=select(pred[:, k]) if not size else np.nan,
                    **operating(y, val),
                )


def schedule(rng, crossed, unequal, nruns, count, spacing, ar, common, region):
    """Event-design GLS noise covariance for two equal partitions of each game."""
    cov = np.zeros((16, 16))
    for run in range(nruns * (1 if crossed else 2)):
        games = [0, 1] if crossed else [run // nruns]
        half = (run % nruns) // (nruns // 2)
        labels = []
        for g in games:
            freq = [1, 2, 3, 4] if unequal and g else [2.5] * 4
            labels.extend(
                np.repeat(
                    np.arange(4) + 4 * (2 * g + half),
                    np.rint(np.array(freq) * count / 10).astype(int),
                )
            )
        labels = rng.permutation(labels)
        keys = np.unique(labels)
        onset = 4 + np.cumsum(spacing + rng.integers(-1, 2, len(labels)))
        elapsed = (np.arange(onset[-1] + 14)[:, None] - onset) * 2
        h = gamma.pdf(elapsed, 6) - gamma.pdf(elapsed, 16) / 6
        x = h @ (labels[:, None] == keys)
        x = np.column_stack([x, np.ones(len(x)), np.linspace(-1, 1, len(x))])
        w = x.copy()
        w[1:] -= ar * x[:-1]
        w[0] *= np.sqrt(1 - ar**2)
        err = np.linalg.inv(w.T @ w)[: len(keys), : len(keys)]
        cov[np.ix_(keys, keys)] += err / (nruns / 2) ** 2
    # Error of a 40-event partition is the reference; preserve the gain with 80.
    cov /= np.mean(np.diag(cov)) * ((nruns / 2) * count / 40)
    # Independent common map per physical run, matched noise across task labels.
    for half in range(2):
        for g in ([0, 1],) if crossed else ([0], [1]):
            indices = np.concatenate(
                [np.arange(4) + 4 * (2 * game + half) for game in g]
            )
            scale = common * (1 if region == 0 else 0.5)
            if common < 0:
                # Stress test: run noise differs by game in opposite ways across regions.
                scale = abs(common) if g[0] == region else abs(common) / 2
            cov[np.ix_(indices, indices)] += scale**2 / (nruns / 2)
    return cov


def designs():
    # Separate effects of crossings, count imbalance and spatially shared run noise.
    for crossed, unequal, c in product([False, True], [False, True], [0.0, 0.7]):
        yield (
            f"{'mixed' if crossed else 'blocked'}_{'unequal' if unequal else 'equal'}_{'run' if c else 'clean'}",
            (crossed, unequal, 2, 40, 8, 0.5, c),
        )
    for name, changes in dict(
        dense=(2, 40, 3, 0.5),
        white=(2, 40, 8, 0),
        repartition=(4, 20, 8, 0.5),
        more_trials=(4, 40, 8, 0.5),
    ).items():
        yield name, (False, True, *changes, 0.7)
    yield "blocked_heterogeneous", (False, False, 2, 40, 8, 0.5, -0.7)
    yield "independent_errors", None


def synthetic(job):
    i, name, spec, draws = job
    rng = np.random.default_rng([261225, i])
    parts = []
    predicted = []
    truth = []
    for r in range(2):
        # Match temporal designs between regions; independent voxel innovations.
        drng = np.random.default_rng([261225, i, 100])
        cov = np.stack(
            [schedule(drng, *spec, r) if spec else np.eye(16) for _ in range(N)]
        )
        predicted.append(evaluate(cov).mean(0))
        b = directions(rng, 64)
        blocks = []
        for start in range(0, draws, 50):
            x = np.linalg.cholesky(cov) @ rng.normal(
                size=(min(50, draws - start), N, 16, 64)
            )
            conditions = list(inject(*moments(x, b), r))
            blocks.append(np.stack([a[3] for a in conditions]))
        truth.append(np.stack([a[2] for a in conditions]))
        parts.append(np.concatenate(blocks, axis=1))
    return list(summarize(np.stack(parts), np.stack(truth), name, np.stack(predicted)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--draws", type=int, default=2000)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(i, name, spec, args.draws) for i, (name, spec) in enumerate(designs())]
        rows = [x for result in pool.map(synthetic, jobs) for x in result]
    pd.DataFrame(rows).to_csv(args.out, index=False, sep="\t", mode="x")
    print("complete", len(rows))
