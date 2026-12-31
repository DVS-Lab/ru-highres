"""Replay fixed choices with new letter schedules and check known-signal recovery."""

import numpy as np
import pandas as pd
from scipy.special import softmax

from deck_choice_fit import fit, design
from prospective import center, features, shuffled_letters, maxima


def statistic(ds, vs):
    x = np.concatenate([design(v, "base", "evsi") for v in vs])
    y = np.concatenate([d.y for d in ds])
    valid = np.concatenate([d.exposed.min(1) > 0 for d in ds])
    hit, premium = [], []
    for d, v in zip(ds, vs, strict=True):
        row = np.arange(len(d.y)), d.y
        unique = v["top"].sum(1) == 1
        hit.append(v["top"][row][unique].mean())
        premium.append(1.5 * center(v["evsi"])[row].mean())
    quiz = np.concatenate([design(v, "base", "quiz_bits") for v in vs])
    quiz_hit = []
    for d, v in zip(ds, vs, strict=True):
        winner = maxima(v["quiz_bits"])
        unique = winner.sum(1) == 1
        quiz_hit.append(winner[np.arange(len(d.y)), d.y][unique].mean())
    return dict(
        quiz_weight=fit(quiz, y)[0][-1],
        quiz_hit=np.mean(quiz_hit),
        evsi_weight=fit(x, y)[0][-1],
        seen_weight=fit(x[valid], y[valid])[0][-1],
        evsi_top=np.mean(hit),
        evsi_premium=np.mean(premium),
    )


def replay(job):
    ds, n, seed = job
    rng = np.random.default_rng(seed)
    draws = [shuffled_letters(d, n, rng) for d in ds]
    rows = []
    for paths in zip(*draws, strict=True):
        v = [
            features(d, letters, archive=False)
            for d, letters in zip(ds, paths, strict=True)
        ]
        rows.append(statistic(ds, v))
    return rows


def recovery(ds, vs, n, seed):
    """Conditional on realized designs; not a forward model of sampling policies."""
    rng = np.random.default_rng(seed)
    y = np.concatenate([d.y for d in ds])
    x = np.concatenate([design(v, "base", "evsi") for v in vs])
    base = x[:, :, :-1]
    offset = base @ fit(base, y)[1]
    z = x[:, :, -1] / x[:, :, -1].std()
    rows = []
    for beta in (-0.15, 0, 0.15):
        cdf = softmax(offset + beta * z, axis=1).cumsum(1)
        for i in range(n):
            draw = (rng.random((len(y), 1)) > cdf[:, :2]).sum(1)
            b = fit(x, draw)[0][-1]
            rows.append(dict(beta=beta, draw=i, recovered=b))
    return pd.DataFrame(rows)


def summarize(draws, obs):
    for name, v in draws.items():
        q = np.quantile(v, [0.025, 0.975])
        left = (1 + (v <= obs[name]).sum()) / (len(v) + 1)
        right = (1 + (v >= obs[name]).sum()) / (len(v) + 1)
        yield dict(
            metric=name,
            observed=obs[name],
            mean=v.mean(),
            q025=q[0],
            q975=q[1],
            p=min(1, 2 * min(left, right)),
            n=len(v),
        )
