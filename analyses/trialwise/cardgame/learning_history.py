"""Counterfactual first-run letter histories with the second run held fixed."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import numpy as np

from deck_data import DISTRIBUTION
from evidence import superiority
from feedback import check
from learning_inputs import DRAWS
from main_context import original, read_scores
from manuscript_stats import tsv
from searchlight import predict
from study import infer, put
from transfer import A, ICT, targets_for, centered


def letters(d):
    return d.deck.to_numpy(int) - 1, np.array(["DKXZ".index(k) for k in d.outcome])


def starting(first, rng, draws):
    deck, k = letters(first)
    ref = np.stack(
        [np.repeat(np.arange(4), np.rint(40 * p).astype(int)) for p in DISTRIBUTION]
    )
    shuffled = rng.permuted(np.broadcast_to(ref, (draws, 3, 40)), axis=-1)
    paths = np.vstack([k, shuffled[:, deck, first.trial.to_numpy(int) - 1]])
    counts = np.ones((1 + draws, 3, 4), int)
    np.add.at(counts, (np.arange(len(paths))[:, None], deck, paths), 1)
    return counts


def history_values(initial, second):
    """Vectorize exact beta comparisons over repeated count configurations."""
    d, k = letters(second)
    steps = np.zeros((len(k) + 1, 3, 4), int)
    steps[1 + np.arange(len(k)), d, k] = 1
    counts = initial[:, None] + steps.cumsum(0)
    totals = counts.sum(-1, keepdims=True)
    check(totals.max() < 100, "Beta lookup range")
    priors = counts[:, :-1] / totals[:, :-1]
    q = priors[:, np.arange(len(k)), d, k]
    change = np.zeros_like(q)
    for i, j in combinations(range(3), 2):
        a, c = counts[:, :, i], counts[:, :, j]
        b, e = totals[:, :, i] - a, totals[:, :, j] - c
        code = ((a * 100 + b) * 100 + c) * 100 + e
        unique, inv = np.unique(code, return_inverse=True)
        vals = [
            superiority(*(int(v // s % 100) for s in [1000000, 10000, 100, 1]))
            for v in unique
        ]
        prob = np.asarray(vals)[inv].reshape(code.shape)
        change += abs(np.diff(prob, axis=1)).sum(-1)
    return q, change * 100 / 12


def norm(x):
    n = np.linalg.norm(x, axis=0)
    check(np.all(n > 1e-8), "Insufficient history variation")
    return x / n


def person(job):
    folder, i = job
    rng = np.random.default_rng([261234, i])
    first, second, act = [
        tsv(folder / f"{t}_{j}.tsv") for t, j in [(ICT, 1), (ICT, 2), (A, 2)]
    ]
    q, u = history_values(starting(first, rng, DRAWS), second)
    np.testing.assert_allclose(q[0], second.p_prior)
    np.testing.assert_allclose(u[0], second.shift_pp, atol=1e-9)
    (y, p), _ = targets_for(second, ICT)
    (points, qa), _ = targets_for(act, A)
    targets = norm(p[0] @ np.column_stack([u.T, q.T]))
    np.testing.assert_allclose(targets[:, 0], y[:, 1], atol=1e-8)
    out = []
    with np.load(folder / "regions.npz") as grid:
        for region in ["ventral", "anterior"]:
            a, b = [
                centered(
                    np.load(folder / f"{t}_2_24.npy", mmap_mode="r")[:, grid[region]]
                )[None]
                for t in [A, ICT]
            ]
            penalty = np.array([a.shape[-1]])
            forward = norm(p[0] @ predict(a, b, points, penalty)[0]).T @ targets
            inverse = points.T @ norm(qa[0] @ predict(b, a, targets, penalty)[0])
            out.append(((forward + inverse) / 2).reshape(2, -1))
    return np.array(out)


def compare(values):
    null = values[:, 1:].mean(0)
    delta = values[:, 0] - values[:, 1:].mean(1)
    z = null - null.mean()
    return dict(
        observed=values[:, 0].mean(),
        replay=null.mean(),
        replay_low=np.quantile(null, 0.025),
        replay_high=np.quantile(null, 0.975),
        replay_p=(1 + np.sum(abs(z) >= abs(delta.mean()))) / (1 + len(z)),
        **infer(delta),
    )


def main():
    w, _, first = original()
    d = read_scores(w, first)
    late = (
        d[(d.i == 2) & (d.j == 2)]
        .groupby("subject")
        .mean(numeric_only=True)
        .loc[first.index]
    )
    with ProcessPoolExecutor(7) as pool:
        z = np.stack(
            list(
                pool.map(
                    person, [(w / "cache" / s, i) for i, s in enumerate(first.index)]
                )
            )
        )
    np.save(Path(os.environ["O"]) / "early_histories.npy", z)
    g = (~first).values
    rows = []
    for r, roi in enumerate(["VS", "AH"]):
        np.testing.assert_allclose(z[:, r, 0, 0], late[roi + "_U"], atol=1e-8)
        contrast = late[roi + "_P"].values[:, None] - z[:, r, 0]
        for key, v in [("P_minus_U", contrast), ("forecast", z[:, r, 1])]:
            for group, values in [
                ("all", v),
                ("ICT_first", v[g]),
                ("ACT_first", v[~g]),
            ]:
                rows.append(dict(roi=roi, metric=key, group=group, **compare(values)))
            # Scale to make the whole-sample mean equal the group difference.
            scaled = v * np.where(g, 1 / g.sum(), -1 / (~g).sum())[:, None] * len(g)
            diff = compare(scaled)
            a = v[:, 0] - v[:, 1:].mean(1)
            from scipy.stats import ttest_ind

            test = ttest_ind(a[g], a[~g], equal_var=False)
            ci = test.confidence_interval()
            rows.append(
                dict(
                    roi=roi,
                    metric=key,
                    group="gap",
                    **{
                        k: diff[k]
                        for k in [
                            "observed",
                            "replay",
                            "replay_low",
                            "replay_high",
                            "replay_p",
                            "mean",
                            "n",
                        ]
                    },
                    low=ci.low,
                    high=ci.high,
                    p=test.pvalue,
                )
            )
    put("history", rows)
    print("Observed history and both late U scores verified", z.shape)


if __name__ == "__main__":
    main()
