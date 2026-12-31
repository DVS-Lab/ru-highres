"""Conditional schedule controls for persistence. Never simulate participants' choices."""

import numpy as np
from deck_data import DISTRIBUTION
from feedback import check
from history_bridge import OLD
from persistence_design import nuisance


def lists(k, draws, rng):
    size, matrix = (36, OLD) if k == 3 else (40, DISTRIBUTION)
    cards = np.stack(
        [np.repeat(np.arange(k), np.rint(row * size).astype(int)) for row in matrix]
    )
    return rng.permuted(np.broadcast_to(cards, (draws, 2, 3, size)), axis=-1)


def histories(deck, letters, keep, k):
    """Forecast from previous *retained* draws. Rows are independent replays."""
    n, m = letters.shape
    counts = np.ones((n, 3, k), int)
    index = np.arange(n)
    bits, exposure = np.empty((2, n, m))
    for j, a in enumerate(deck):
        total = counts[:, a].sum(1)
        key = index, a, letters[:, j]
        bits[:, j] = np.log2(total / counts[key])
        exposure[:, j] = total - k
        counts[key] += keep[:, j]
    return bits, exposure


def replay(d, k, draws, rng, common=False):
    """Fresh finite lists under a sharp no-letter-dependence reference."""
    if common:
        # First 36 slots of each run only; both designs use the identical choices.
        # For a 40-slot list, the remaining four cards are never used.
        d = d[d.trial <= 36].copy()
        d.loc[d.trial == 36, "eligible"] = False
        d["exposure"] = d.state.eq("shown").groupby(d.deck).cumsum() - d.state.eq(
            "shown"
        ).astype(int)
    s = d[d.state.eq("shown")]
    deck = s.deck.to_numpy(int) - 1
    letters = lists(k, draws, rng)[
        :, s.run.to_numpy() - 1, deck, s.trial.to_numpy() - 1
    ]
    bits, exposure = histories(deck, letters, np.ones_like(letters), k)
    np.testing.assert_allclose(exposure[0], s.exposure)
    t = s[s.eligible]
    x = bits[:, s.eligible]
    z = ((x - x.mean(1, keepdims=True)) / x.std(1, ddof=1, keepdims=True)).T
    h, y = nuisance(t), t.stay.to_numpy()
    r = z - h @ (np.linalg.pinv(h) @ z)
    out = dict(slope=(y @ r) / (r * r).sum(0))
    if not common and k == 3:
        f = t.fixed.to_numpy(float)
        a = np.column_stack([h, f])
        both = np.column_stack([z, z * f[:, None]])
        main, prod = np.split(both - a @ (np.linalg.pinv(a) @ both), 2, axis=1)
        res = prod - main * ((main * prod).sum(0) / (main * main).sum(0))
        out["interaction"] = (y @ res) / (res * res).sum(0)
    return out


def thin(d, draws, rng):
    """Mask current feedback in triplets. The final singleton has omission chance 1/3."""
    s = d[d.state.eq("shown")]
    deck = s.deck.to_numpy(int) - 1
    j = s.trial.to_numpy() - 1
    omit = rng.integers(3, size=(draws, 2, 14))
    keep = omit[:, s.run.to_numpy() - 1, j // 3] != (j % 3)
    letters = np.broadcast_to(["DKXZ".index(c) for c in s.display], keep.shape)
    bits, exposure = histories(deck, letters, keep, 4)
    mask = keep & s.eligible.to_numpy()
    n = mask.sum(1, keepdims=True)
    check(n.min() >= 15, "Sparse thinned replay")
    y = s.stay.fillna(0).to_numpy()
    h = nuisance(s)
    h = np.broadcast_to(h, (draws, *h.shape)).copy()
    h[:, :, 4], h[:, :, 5] = exposure, np.log1p(exposure)
    h *= mask[:, :, None]
    x = (bits - (bits * mask).sum(1, keepdims=True) / n) * mask
    z = x / np.sqrt((x * x).sum(1, keepdims=True) / (n - 1))
    r = z - (h @ (np.linalg.pinv(h, rcond=1e-10) @ z[:, :, None]))[:, :, 0]
    check((r * r).sum(1).min() > 1e-9, "No conditional variation")
    return (r @ y) / (r * r).sum(1)
