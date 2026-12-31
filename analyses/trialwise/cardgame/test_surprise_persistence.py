"""Synthetic controls for adjacency, visibility, design contrasts and replay."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent,
        here.parent / "pass2",
        here.parent / "cardvalue",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]
from behavior_intake import fixture, observe  # noqa: E402
from history_bridge import OLD  # noqa: E402
from deck_data import DISTRIBUTION  # noqa: E402
from persistence_design import (  # noqa: E402
    conditional,
    fit,
    nuisance,
    split,
    transitions,
    transport,
    standard,
)
from persistence_replay import histories, lists, replay, thin  # noqa: E402
from surprise_persistence import design, pooled  # noqa: E402


def sample(k):
    events, _, _ = fixture(1, k)
    events["hidden"] = "D"
    events["layout"] = "123"
    d = observe(events, k)
    return d[d.task.eq("ICT")].reset_index(drop=True)


def test_visibility_and_moved_deck_are_not_button_or_future_feedback():
    d = sample(3)
    d.loc[3, "layout"] = "231"
    d.loc[3, "side"] = "231".index(str(int(d.loc[3, "deck"]))) + 1
    d.loc[4, "layout"] = "312"
    d.loc[4, "side"] = "312".index(str(int(d.loc[4, "deck"]))) + 1
    a = transitions(d, 3)
    assert not a.loc[0, "pair"] and not a.loc[35, "pair"]
    assert a.loc[2, "pair"] and not a.loc[2, "eligible"]
    assert a.loc[4, "eligible"] and a.loc[5, "state"] == "omission"
    assert not a.loc[3, "fixed"]
    assert a.loc[3, "repeat_button"] == float(a.loc[3, "side"] == a.loc[4, "side"])
    d["hidden"] = "X"
    b = transitions(d, 3)
    np.testing.assert_allclose(a.draw_bits[a.eligible], b.draw_bits[b.eligible])
    h, x, y = design(a, "omission")
    assert len(y) == a.pair.sum() and set(x.ravel()) == {0, 1}


def test_recovery_of_effect_and_interaction():
    rng = np.random.default_rng(123)
    x, extra = rng.normal(size=(2, 200))
    f = rng.integers(0, 2, len(x))
    h = np.column_stack([np.ones(len(x)), extra])
    y = 0.15 + 0.1 * extra + 0.07 * f - 0.02 * x + 0.12 * x * f
    np.testing.assert_allclose(conditional(x, h, y, f), [-0.02, 0.10, 0.12])
    parts = split(x, h, y, x + extra + rng.normal(size=len(x)))
    assert parts["between"] + parts["within"] == pytest.approx(fit(x, h, y))
    assert 0 < parts["share"] < 1
    np.testing.assert_allclose(
        conditional(x, h, y + 0.02 * x - 0.12 * x * f, f), 0, atol=1e-10
    )
    with pytest.raises(ValueError, match="Unsupported"):
        conditional(x, h, y, np.zeros(len(x)))


def test_pool_rejects_no_support():
    h = np.ones((10, 1))
    with pytest.raises(ValueError, match="Unidentified"):
        pooled([1, 2, 3], lambda _: (h, h, np.arange(10)), {"slope": [1]})


def test_hidden_history_excluded_across_decks():
    bits, n = histories(
        np.array([1, 1, 1, 2]),
        np.array([[2, 2, 2, 2]]),
        np.array([[False, True, True, True]]),
        3,
    )
    np.testing.assert_allclose(n, [[0, 0, 1, 0]])
    np.testing.assert_allclose(bits, np.log2([[3, 3, 2, 3]]))


@pytest.mark.parametrize("k,matrix", [(3, OLD), (4, DISTRIBUTION)])
def test_replay_includes_prior_run_and_correct_quota(k, matrix):
    rng = np.random.default_rng(42)
    cards = lists(k, 50, rng)
    for i in range(k):
        np.testing.assert_allclose(
            (cards == i).mean(3), np.broadcast_to(matrix[:, i], (50, 2, 3))
        )
    d = transitions(sample(k), k)
    for j in [3, 4]:
        out = replay(d, j, 50, rng, common=True)
        assert out["slope"].shape == (50,)
        assert np.isfinite(out["slope"]).all()
    if k == 4:
        assert np.isfinite(thin(d, 40, rng)).all()
    u = d[d.state == "shown"]
    code = pd.Series(["DKXZ".index(c) for c in u.display]).to_numpy()
    bits, _ = histories(
        u.deck.to_numpy(int) - 1, code[None, :], np.ones((1, len(u)), bool), k
    )
    np.testing.assert_allclose(bits[0], u.surprise)


def test_reference_mixture_removes_fourth_letter_but_keeps_preceding_history():
    d = transitions(sample(4), 4)
    a = d[d.eligible].copy()
    a["programmed"] = [
        DISTRIBUTION[int(j) - 1, "DKXZ".index(c)]
        for j, c in zip(a.deck, a.display, strict=True)
    ]
    h, z, y = nuisance(a), standard(a.surprise), a.stay.to_numpy()
    coef, n = transport(a, z, h, y, DISTRIBUTION)
    assert coef == pytest.approx(fit(z, h, y))
    assert n == len(y)
    target = np.column_stack([OLD, np.zeros(3)])
    co, _ = transport(a, z, h, y, target)
    y2 = y + 100 * a.display.eq("Z").to_numpy()
    assert transport(a, z, h, y2, target)[0] == pytest.approx(co)
