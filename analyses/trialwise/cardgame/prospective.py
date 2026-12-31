"""ICT deck values from the information available before each choice."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import digamma

from deck_replay import gain
from feedback import check
from history_bridge import BANK
from persistence_replay import lists


@dataclass
class Decisions:
    person: str
    k: int
    y: np.ndarray
    run: np.ndarray
    slot: np.ndarray
    letters: np.ndarray
    prior_shown: np.ndarray
    controls: np.ndarray
    exposed: np.ndarray
    feedback_chance: np.ndarray
    habit: np.ndarray


def decisions(d, k):
    """Build option-specific histories, with distinct motor and deck lags."""
    check(
        d.task.eq("ICT").all() and d.person.nunique() == 1, "One ICT history required"
    )
    check(
        d.trial.to_list() == list(range(1, 37 if k == 3 else 41)) * 2, "Incomplete run"
    )
    selected, seen = np.zeros((2, 3), int)
    by_run = []
    last_side = None
    rows = []
    for r in d.itertuples():
        if r.trial == 1:
            by_run = []
            last = np.zeros(3)
            local = np.zeros(3)
            last_side = None
            prior = "start"
        if (r.trial - 1) % 3 == 0:
            withheld = False
            missed = 0
        if r.state == "miss":
            by_run.append(np.zeros(3))
            last_side = None
        else:
            j = int(r.deck) - 1
            side = np.argsort(list(r.layout))
            check(
                side[j] == int(r.side) - 1 and seen[j] == r.exposure,
                "Layout or exposure error",
            )
            lags = [
                by_run[-i] if len(by_run) >= i else np.zeros(3) for i in range(1, 6)
            ]
            features = np.column_stack(
                [
                    np.eye(3)[:, :2],
                    *lags,
                    lags[0] * (prior == "omission"),
                    local,
                    np.log1p(r.trial - last),
                    last == 0,
                    seen,
                    np.log1p(seen),
                    1 / (k + seen),
                    seen == seen.min(),
                    np.eye(11)[np.minimum(seen, 10), :10],
                ]
            )
            # Reduced baseline: history and recency without displayed exposure counts.
            habit = np.column_stack(
                [
                    np.eye(3)[:, :2],
                    *lags,
                    lags[0] * (prior == "omission"),
                    np.log1p(r.trial - last),
                    last == 0,
                ]
            )
            if k == 3:
                habit = np.column_stack([habit, np.eye(3)[side, :2], side == last_side])
                features = np.column_stack(
                    [
                        features,
                        np.eye(3)[side, :2],
                        side == last_side,
                        selected,
                        np.log1p(selected),
                    ]
                )
            # Unknown schedule in the main model. Sensitivity: a player aware of
            # triplets knows an omission is due if none occurred by slot three.
            chance = (
                1 if k == 4 or withheld else 1 - 1 / (3 - (r.trial - 1) % 3 + missed)
            )
            code = "DKXZ".index(r.display) if r.state == "shown" else -1
            rows.append(
                (
                    j,
                    r.run - 1,
                    r.trial - 1,
                    code,
                    prior == "shown",
                    features,
                    seen.copy(),
                    chance,
                    habit,
                )
            )
            by_run.append(np.eye(3)[j])
            last_side = side[j]
            last[j] = r.trial
            local[j] += 1
            selected[j] += 1
            seen[j] += int(r.state == "shown")
        prior = r.state
        # A missed trial makes the remaining triplet schedule ambiguous.
        withheld = withheld or r.state == "omission"
        missed += int(r.state == "miss")
    return Decisions(
        d.person.iloc[0], k, *(np.stack(col) for col in zip(*rows, strict=True))
    )


def bank():
    pairs = list(combinations(range(3), 2))
    weights = np.zeros((3, 3))
    for i, pair in enumerate(BANK):
        weights[pairs.index(tuple(sorted(pair))), i // 3] += 1
    return weights


def pre_draw(d, letters):
    """No updating from hidden draws; no use of a scored choice or outcome."""
    counts = np.zeros((len(d.y), 3, d.k), int)
    shown = d.letters >= 0
    counts[np.flatnonzero(shown), d.y[shown], letters[shown]] = 1
    before = 1 + np.cumsum(counts, axis=0) - counts
    np.testing.assert_array_equal(before.sum(-1) - d.k, d.exposed)
    return before


def values(counts, archive=False):
    total = counts.sum(-1)
    p = counts / total[..., None]
    entropy = -np.sum(p * np.log2(p), axis=-1)
    # I(next observation; categorical probabilities | evidence), in bits.
    noise = digamma(total + 1) - (p * digamma(counts + 1)).sum(-1)
    eig = entropy - noise / np.log(2)
    evsi = gain(counts)
    check(np.all(evsi >= -1e-9) and np.all(eig > 0), "Invalid prospective value")
    data = dict(
        evsi=np.maximum(0, evsi),
        eig=eig,
        entropy=entropy,
        novel=((counts == 1) * p).sum(-1),
        distinct=(counts > 1).sum(-1),
    )
    if archive:
        data["bank"] = np.maximum(0, gain(counts, bank()))
    data["quiz_bits"] = np.maximum(0, gain(counts, uncertainty=True))
    return data


def maxima(x):
    return (x.max(axis=-1, keepdims=True) - x < 1e-9).astype(float)


def center(x):
    return x - x.mean(axis=1, keepdims=True)


def features(d, letters=None, archive=True):
    letters = d.letters if letters is None else letters
    counts = pre_draw(d, letters)
    v = values(counts, archive and d.k == 3)
    x = d.controls
    previous = np.zeros((len(d.y), 3, 2))
    idx = np.flatnonzero(d.prior_shown)
    lag = idx - 1
    c = counts[lag, d.y[lag], letters[lag]]
    previous[idx, d.y[lag], 0] = c == 1
    previous[idx, d.y[lag], 1] = np.log2((d.exposed[lag, d.y[lag]] + d.k) / c)
    familiar = np.stack([v[key] for key in ("novel", "distinct", "entropy")], axis=2)
    v.update(
        habit=center(d.habit),
        history=center(x),
        base=center(np.concatenate([x, familiar, previous], axis=2)),
        least=maxima(-d.exposed),
        top=maxima(v["evsi"]),
        triplet=v["evsi"] * d.feedback_chance[:, None],
    )
    early = d.exposed.min(1) == 0
    v["early"] = v["evsi"] * early[:, None]
    v["block"] = np.concatenate([v["base"], v["base"] * early[:, None, None]], axis=2)
    v["logevsi"] = np.log1p(v["evsi"])
    return v


def shuffled_letters(d, n, rng):
    return lists(d.k, n, rng)[:, d.run, d.y, d.slot]
