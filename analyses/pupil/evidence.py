"""Score changes in deck comparisons for the 12 bonus questions."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import betaln

LETTERS = "DKXZ"


@lru_cache(maxsize=8192)
def superiority(a, b, c, d):
    """P(Beta(a,b) > Beta(c,d)) for independent positive integer shapes."""
    i = np.arange(a)
    return np.exp(betaln(c + i, b + d) - np.log(b + i) - betaln(1 + i, b) - betaln(c, d)).sum()


def comparisons(counts):
    # Independent Dirichlet deck beliefs; each letter has a beta marginal.
    totals = counts.sum(axis=1)
    return np.array(
        [
            superiority(
                counts[j, k], totals[j] - counts[j, k], counts[h, k], totals[h] - counts[h, k]
            )
            for j, h in combinations(range(3), 2)
            for k in range(4)
        ]
    )


def bonus_accuracy(rows):
    """Model only: score final beliefs against the 12 BonusTask.m answers."""
    counts = np.ones((3, 4), dtype=int)
    for row in rows.itertuples():
        counts[int(row.deck) - 1, LETTERS.index(row.outcome)] += 1
    # Sorted deck pairs (1,2), (1,3), (2,3), each in D K X Z order.
    winners = np.array([[1, 1, 1, 2], [1, 1, 3, 3], [2, 2, 3, 2]])
    first_wins = (winners == np.array([[1], [1], [2]])).ravel()
    chance = comparisons(counts)
    return float(
        np.where(
            np.isclose(chance, 0.5, rtol=0, atol=1e-12), 0.5, (chance > 0.5) == first_wins
        ).mean()
    )


def score_letters(rows, prior=1):
    """One chronological participant; never filter on eye data before scoring."""
    if not isinstance(prior, int) or prior < 1:
        raise ValueError("Expected a positive integer prior")
    counts = np.full((3, 4), prior)
    old = comparisons(counts)
    changes = []
    for row in rows.itertuples():
        if row.deck not in (1, 2, 3) or row.outcome not in tuple(LETTERS):
            raise ValueError("Invalid deck or letter")
        counts[int(row.deck) - 1, LETTERS.index(row.outcome)] += 1
        new = comparisons(counts)
        # An unsigned evidence shift is not necessarily a better decision.
        changes.append(100 * np.mean(np.abs(new - old)))
        old = new
    return np.array(changes)
