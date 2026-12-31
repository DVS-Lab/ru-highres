"""Conditional letter-schedule replay of ACT/ICT transfer with fixed choices and maps."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from continuous import controls
from deck_data import DISTRIBUTION
from evidence import LETTERS, superiority
from feedback import check
from manuscript_stats import tsv
from persistence_replay import lists
from prepare import js
from quiz_outcomes import entropy, ROIS
from searchlight import predict
from transfer import A, ICT, KEYS, targets_for, centered


TERMS = ("Q", "S", "U", "P", "Q_core", "Q_net")


def signals(deck, letters):
    """Compute all 12 before/after probabilities exactly, including between-run history."""
    changes = np.zeros((*letters.shape, 3, 4), int)
    changes[np.arange(len(letters))[:, None], np.arange(len(deck)), deck, letters] = 1
    post = 1 + changes.cumsum(axis=1)
    rest = post.sum(-1, keepdims=True) - post
    i, j = np.triu_indices(3, 1)
    a, b, c, d = (v[:, :, s, :] for s in (i, j) for v in (post, rest))
    check(post.sum(-1).max() < 100, "Count overflow")
    code = ((a * 100 + b) * 100 + c) * 100 + d
    keys, inv = np.unique(code, return_inverse=True)
    p = np.array(
        [
            superiority(
                int(k // 1000000),
                int(k // 10000 % 100),
                int(k // 100 % 100),
                int(k % 100),
            )
            for k in keys
        ]
    )
    after = p[inv].reshape(*letters.shape, 12)
    before = np.concatenate([np.full_like(after[:, :1], 0.5), after[:, :-1]], axis=1)
    q = entropy(before) - entropy(after)
    u = 100 * abs(after - before).mean(-1)
    prior = post - changes
    forecast = (
        prior[np.arange(len(letters))[:, None], np.arange(len(deck)), deck, letters]
        / prior.sum(-1)[:, np.arange(len(deck)), deck]
    )
    return np.stack([q, -np.log2(forecast), u, DISTRIBUTION[deck, letters]], axis=-1)


def normalize(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    check(np.all(norm > 1e-9), "Replay lost support")
    return x / norm


def residual(a, x):
    return a - x @ (np.linalg.pinv(x, rcond=1e-9) @ a)


def score(raw, letters, frame, act, reverse):
    """Batch the same ridge decoder over alternative histories. Features stay fixed."""
    base = controls(frame, "points", "feedback", True)
    base = np.column_stack([base, np.log1p(frame.exposure)])
    # 'points' skips actual outcome dummies. Append each replay's own dummies.
    h = np.concatenate(
        [
            np.broadcast_to(base, (*letters.shape, base.shape[1])),
            np.eye(4)[letters][:, :, 1:],
        ],
        axis=2,
    )
    unscaled = residual(raw, h)
    y = normalize(unscaled[:, :, :3])
    # In a replay, deck and letter dummies can span all programmed odds.
    # Drop only that column in the adjustment and mark its own score undefined.
    p = unscaled[:, :, 3:]
    size = np.linalg.norm(p, axis=1, keepdims=True)
    missing = size[:, 0, 0] < 1e-9
    y = np.concatenate(
        [y, np.divide(p, size, out=np.zeros_like(p), where=size >= 1e-9)], axis=2
    )
    z = residual(np.broadcast_to(act, (*letters.shape, act.shape[1])), h)
    trial = [y]
    forward = [y.transpose(0, 2, 1) @ normalize(z)]
    for cols in [[1, 2], [1, 2, 3]]:
        controls_y = y[:, :, cols]
        r = normalize(residual(y[:, :, :1], controls_y))
        pred = normalize(residual(z, controls_y))
        trial.append(r)
        forward.append(r.transpose(0, 2, 1) @ pred)
    yt = np.concatenate(trial, axis=2)
    # Reverse matrices already contain the held-out ACT nuisance projector.
    back = []
    for kernel, target in reverse:
        response = kernel @ yt
        response[missing, :, 3] = 1
        out = normalize(response)
        back.append(np.einsum("btk,t->bk", out, target))
    scores = (np.concatenate(forward, axis=1).mean(2) + np.mean(back, axis=0)) / 2
    scores[missing, 3] = np.nan
    return scores


def worker(job):
    folder, n, seed = job
    frames = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    maps = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy", mmap_mode="r") for k in KEYS}
    data = pd.concat([frames[ICT, j] for j in (1, 2)], ignore_index=True)
    deck = data.deck.to_numpy(int) - 1
    run = data.run.to_numpy(int) - 1
    t = data.trial.to_numpy(int) - 1
    rng = np.random.default_rng(seed)
    cards = lists(4, n, rng)[:, run, deck, t]
    letters = np.vstack([[LETTERS.index(x) for x in data.outcome], cards])
    raw = signals(deck, letters)
    labs = {j: targets_for(frames[A, j], A)[0] for j in (1, 2)}
    by_roi = []
    with np.load(folder / "regions.npz") as masks:
        for roi in ROIS:
            x = {k: centered(v[:, masks[roi]])[None] for k, v in maps.items()}
            count = np.array([masks[roi].sum()])
            scores = []
            for j in (1, 2):
                b = x[ICT, j]
                act, reverse = [], []
                for i in (1, 2):
                    a = x[A, i]
                    y, p = labs[i]
                    act.append(predict(a, b, y, count)[0, :, 0])
                    kernel = p[0] @ predict(b, a, np.eye(b.shape[1]), count)[0]
                    reverse.append((kernel, y[:, 0]))
                keep = run == j - 1
                scores.append(
                    score(
                        raw[:, keep],
                        letters[:, keep],
                        frames[ICT, j],
                        np.column_stack(act),
                        reverse,
                    )
                )
            by_roi.append(np.mean(scores, axis=0))
    return np.stack(by_roi, axis=1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--estimates", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--draws", type=int, default=2000)
    args = cli.parse_args()
    os.umask(0o077)
    roster = js(args.cache / "groups.json")["screen19"]
    ref = (
        tsv(args.estimates / "scores.tsv")
        .query("readout=='transfer'")
        .set_index(["subject", "roi"], verify_integrity=True)
    )
    jobs = [
        (args.cache / "cache" / s, args.draws, [261231, i])
        for i, s in enumerate(roster)
    ]
    samples = []
    with ProcessPoolExecutor(args.workers) as pool:
        for s, x in zip(roster, pool.map(worker, jobs), strict=True):
            np.testing.assert_allclose(
                x[0], ref.loc[s].loc[list(ROIS), list(TERMS)], atol=1e-8, rtol=0
            )
            samples.append(x)
            print("Validated", len(samples), "participants", flush=True)
    check(len(samples) == 19, "Incomplete group")
    avg = np.mean(samples, axis=0)
    vs, ds, ah, ph = avg.transpose(1, 0, 2)
    out = []
    for name, v in list(zip(ROIS, avg.transpose(1, 0, 2), strict=True)) + [
        ("VS-AH", vs - ah),
        ("striatum-hippocampus", (vs + ds - ah - ph) / 2),
    ]:
        frame = pd.DataFrame(v, columns=TERMS)
        for key in ["S", "U"]:
            frame["Q_minus_" + key] = frame.Q - frame[key]
            frame["Q_plus_" + key] = frame.Q + frame[key]
            frame["P_minus_" + key] = frame.P - frame[key]
        for key, col in frame.items():
            obs, draws = col.iloc[0], col.to_numpy()[1:]
            draws = draws[np.isfinite(draws)]
            check(
                len(draws) == args.draws or key.startswith("P"),
                "Missing primary replay",
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            p = (
                2
                * (1 + min((draws <= obs).sum(), (draws >= obs).sum()))
                / (len(draws) + 1)
            )
            out.append(
                dict(
                    roi=name,
                    term=key,
                    observed=obs,
                    mean=draws.mean(),
                    low=lo,
                    high=hi,
                    p=min(1, p),
                    n=len(draws),
                )
            )
    pd.DataFrame(out).to_csv(
        args.estimates / "aggregate/replay.tsv", sep="\t", index=False, mode="x"
    )
    np.savez(args.estimates / "replay.npz", values=avg, terms=TERMS, regions=ROIS)


if __name__ == "__main__":
    main()
