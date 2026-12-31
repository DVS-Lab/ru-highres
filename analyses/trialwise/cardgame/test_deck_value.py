"""Synthetic controls for prospective choice design, value and prediction."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import entr, softmax, log_softmax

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
from deck_choice_fit import fit, deletion_scores  # noqa: E402
from history_bridge import comparison_prob  # noqa: E402
from prospective import bank, center, decisions, features, values, pre_draw, maxima  # noqa: E402


def evaluate(c, weights, bits):
    p = comparison_prob(c)
    score = -(entr(p) + entr(1 - p)) / np.log(2) if bits else 100 * np.maximum(p, 1 - p)
    return score @ weights.ravel() / weights.sum()


@pytest.mark.parametrize("k", [3, 4])
def test_expected_quiz_values_by_exhaustive_averaging(k):
    rng = np.random.default_rng(19)
    grids = rng.integers(1, 10, size=(12, 3, k))
    v = values(grids, archive=k == 3)
    for i, c in enumerate(grids):
        for name in ["evsi", "quiz_bits"] + (["bank"] if k == 3 else []):
            weights = bank() if name == "bank" else np.ones((3, k))
            before = evaluate(c, weights, name == "quiz_bits")
            for j in range(3):
                after = 0
                for a in range(k):
                    possible = c.copy()
                    possible[j, a] += 1
                    after += (
                        c[j, a]
                        / c[j].sum()
                        * evaluate(possible, weights, name == "quiz_bits")
                    )
                assert v[name][i, j] == pytest.approx(after - before, abs=1e-10)
    if k == 3:
        assert bank().tolist() == [[1, 1, 1], [1, 1, 2], [1, 1, 0]]


@pytest.mark.parametrize("k", [3, 4])
def test_predictions_precede_outcomes_and_preserve_misses(k):
    a, _, _ = fixture(1, k)
    a["layout"] = "123"

    def build(a):
        r = observe(a, k)
        return decisions(r[r.task.eq("ICT")], k)

    d = build(a)
    assert not d.prior_shown[1] and not d.prior_shown[d.run == 1][0]
    assert d.slot[1] == 2
    c = pre_draw(d, d.letters)
    assert (c[0] == 1).all() and (c[d.run == 1][0] > 1).any()
    if k == 3:
        assert d.letters[1] == -1
        np.testing.assert_array_equal(c[1], c[2])
        assert d.feedback_chance[1] == pytest.approx(0.5)
        assert not d.prior_shown[2]
    v = features(d)
    assert maxima(v["evsi"])[0].sum() == 3
    # Change both the current choice and the current letter, preserving prior events.
    ix = a.task.eq("ICT") & a.run.eq(1) & a.trial.eq(4)
    deck = 1 + int(a.loc[ix, "deck"].item()) % 3
    a.loc[ix, ["deck", "side", "display"]] = [deck, deck, "D"]
    alt = features(build(a))
    for key in v:
        np.testing.assert_allclose(v[key][:3], alt[key][:3])


def test_positive_weight_and_cv_omit_entire_people():
    rng = np.random.default_rng(234)
    x = center(rng.normal(size=(3000, 3, 2)))
    y = (
        rng.random((len(x), 1))
        > np.cumsum(softmax(x @ np.array([-0.3, 0.5]), axis=1), axis=1)[:, :2]
    ).sum(1)
    b, coef = fit(x, y)
    assert b[1] > 0
    np.testing.assert_allclose(coef, [-0.3, 0.5], atol=0.08)
    xs, ys = np.split(x, 5), np.split(y, 5)
    tops = [maxima(a[:, :, 1]) for a in xs]
    _, scores = deletion_scores(xs, ys, tops, [np.ones(len(a), bool) for a in xs])
    for omit in [[], [0], [0, 1]]:
        if not omit:
            continue
        test = omit[0]
        use = [j for j in range(5) if j not in omit]
        _, ref = fit(
            np.concatenate([xs[j] for j in use]), np.concatenate([ys[j] for j in use])
        )
        log = log_softmax(xs[test] @ ref, axis=1)[np.arange(len(ys[test])), ys[test]]
        assert scores[0 if len(omit) == 1 else omit[1] + 1, test, 0] == pytest.approx(
            log.mean() / np.log(2)
        )
