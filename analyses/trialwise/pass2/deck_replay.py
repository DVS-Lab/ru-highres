"""Conditional ICT schedule replay with exact pairwise Beta decision values."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.special import betaln

from bonus_value import expected_gain
from deck_data import DISTRIBUTION, publish
from deck_learning import held_out
from deck_strategy import histories
from evidence import superiority
from feedback import check
from manuscript_stats import tsv
from prepare import js
from transfer import ICT


def gain(counts, weights=None, uncertainty=False):
    """Evaluate each pair once per letter. A non-match increments beta, a match alpha."""
    i, j = np.triu_indices(3, 1)
    if weights is None:
        weights = np.ones((3, counts.shape[-1]))
    weights = np.asarray(weights, float)
    check(
        weights.shape == (3, counts.shape[-1])
        and (weights >= 0).all()
        and weights.sum() > 0,
        "Invalid question weights",
    )
    rest = counts.sum(-1, keepdims=True) - counts
    a, b, c, d = [v[..., k, :] for k in (i, j) for v in (counts, rest)]
    code = ((a * 100 + b) * 100 + c) * 100 + d
    check(counts.sum(-1).max() < 100, "Pair lookup overflow")
    lookup, idx = np.unique(code, return_inverse=True)
    aa, bb, cc, dd = [lookup // power % 100 for power in (1000000, 10000, 100, 1)]
    p = np.array(
        [
            superiority(int(w), int(x), int(y), int(z))
            for w, x, y, z in zip(aa, bb, cc, dd, strict=True)
        ]
    )
    # Beta recurrence: incrementing alpha adds K/alpha, beta subtracts K/beta.
    k = np.exp(betaln(aa + cc, bb + dd) - betaln(aa, bb) - betaln(cc, dd))

    def delta(prob, alpha, beta):
        if uncertainty:
            from scipy.special import entr

            def bits(q):
                q = np.clip(q, 0, 1)
                return (entr(q) + entr(1 - q)) / np.log(2)

            v = bits(prob) - (
                alpha * bits(prob + k / alpha) + beta * bits(prob - k / beta)
            ) / (alpha + beta)
            return (v[idx].reshape(code.shape) * weights).sum(-1)
        m = prob - 0.5
        v = (alpha * abs(m + k / alpha) + beta * abs(m - k / beta)) / (
            alpha + beta
        ) - abs(m)
        return (v[idx].reshape(code.shape) * weights).sum(-1)

    first = delta(p, aa, bb)
    second = delta(1 - p, cc, dd)
    values = np.stack(
        [
            first[..., 0] + first[..., 1],
            second[..., 0] + first[..., 2],
            second[..., 1] + second[..., 2],
        ],
        axis=-1,
    )
    return values * (1 if uncertainty else 100) / weights.sum()


def person(job):
    folder, index, draws = job
    rng = np.random.default_rng([261229, index])
    rows = pd.concat([tsv(folder / f"{ICT}_{j}.tsv") for j in (1, 2)])
    h, _ = histories(rows, ICT)
    y = rows.deck.to_numpy(int) - 1
    t = rows.trial.to_numpy(int) - 1
    run = rows.run.to_numpy(int) - 1
    ref = np.stack(
        [np.repeat(np.arange(4), np.rint(40 * p).astype(int)) for p in DISTRIBUTION]
    )
    schedules = rng.permuted(np.broadcast_to(ref, (draws, 2, 3, 40)), axis=-1)
    letters = np.vstack(
        [["DKXZ".index(v) for v in rows.outcome], schedules[:, run, y, t]]
    )
    x = np.zeros((draws + 1, len(y), 3, 4), dtype=int)
    x[np.arange(draws + 1)[:, None], np.arange(len(y)), y, letters] = 1
    counts = 1 + x.cumsum(1) - x
    ev = gain(counts)
    np.testing.assert_allclose(
        ev[0], np.stack([expected_gain(m) for m in counts[0]]), atol=1e-9
    )
    chosen = ev[:, np.arange(len(y)), y]
    difference = 1.5 * (chosen - ev.mean(2))
    skill = []
    p = counts / counts.sum(3, keepdims=True)
    forecast = p[np.arange(draws + 1)[:, None], np.arange(len(y)), y, letters]
    np.testing.assert_allclose(forecast[0], rows.p_prior)
    for j in (0, 1):
        skill.append(np.log2(forecast[:, run == j] / 0.25).mean(1))
    n = counts[0].sum(-1) - 4
    repeat = np.zeros((len(y), 3))
    valid = np.flatnonzero((np.diff(t) == 1) & (np.diff(run) == 0))
    repeat[valid + 1, y[valid]] = 1
    base = np.concatenate(
        [
            np.broadcast_to(np.eye(3), (len(y), 3, 3)),
            repeat[:, :, None],
            n[:, :, None],
            np.log1p(n)[:, :, None],
            1 / (4 + n[:, :, None]),
            np.zeros((len(y), 3, 1)),
            h[:, :, :-1],
        ],
        axis=2,
    )
    extra = np.stack([-(p * np.log2(p)).sum(3), p @ np.arange(1, 5), ev], axis=-1)
    return dict(
        y=y,
        base=base - base.mean(1, keepdims=True),
        extra=extra - extra.mean(2, keepdims=True),
        metrics=np.stack(
            [
                difference.mean(1),
                difference[:, run == 0].mean(1),
                difference[:, run == 1].mean(1),
                skill[1] - skill[0],
                skill[1],
            ],
            axis=1,
        ),
    )


def replay(i):
    samples = [
        (np.concatenate([v["base"], v["extra"][i]], axis=2), v["y"]) for v in DATA
    ]
    k = samples[0][0].shape[-1]
    vals = []
    for _, ((base, _), (full, coef)) in held_out(samples, -1, (k - 1, k)):
        vals.append([(full - base).mean(), coef])
    return np.mean(vals, axis=0)


def initialize(data):
    global DATA
    DATA = data


def main():
    root, out = [Path(os.environ[k]) for k in ("W", "OUT")]
    cohort = js(root / "groups.json")["screen19"]
    draws = 500
    with ProcessPoolExecutor(12) as pool:
        data = list(
            pool.map(
                person, [(root / "cache" / s, i, draws) for i, s in enumerate(cohort)]
            )
        )
    metrics = np.mean([v["metrics"] for v in data], axis=0)
    initialize(data)
    ref = tsv(out / "export/strategy.tsv").query(
        "spec=='rich' and task=='ICT' and period=='overall'"
    )
    observed = replay(0)
    np.testing.assert_allclose(observed[0], ref["mean"].item(), atol=1e-6)
    print("Checked observed", flush=True)
    with ProcessPoolExecutor(18, initializer=initialize, initargs=(data,)) as pool:
        stats = [observed]
        for i, row in enumerate(pool.map(replay, range(1, draws + 1)), 1):
            stats.append(row)
            if i % 50 == 0:
                print("completed", i, flush=True)
    values = np.column_stack([metrics, stats])
    np.save(out / "schedule_draws.npy", values)
    records = []
    for name, v in zip(
        (
            "overall",
            "early",
            "late",
            "skill_change",
            "skill_late",
            "increment",
            "coefficient",
        ),
        values.T,
        strict=True,
    ):
        z = v[1:]
        records.append(
            dict(
                metric=name,
                observed=v[0],
                draws=draws,
                mean=z.mean(),
                low=np.quantile(z, 0.025),
                high=np.quantile(z, 0.975),
                below=(z <= v[0]).sum(),
                above=(z >= v[0]).sum(),
            )
        )
    publish(out, "replay", records)


if __name__ == "__main__":
    main()
