"""Synthetic checks of omission handling, alignment and cross-study definitions."""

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
from behavior_intake import observe, fixture  # noqa: E402
from history_bridge import history, free_choices, matched_slopes  # noqa: E402
from purchase_learning import adjust, order_correlations  # noqa: E402
from surprise_bridge import paired_targets, history_digest  # noqa: E402
from transfer import ICT  # noqa: E402


@pytest.mark.parametrize("k", [3, 4])
def test_information_before_not_after_draw(k):
    a, _, _ = fixture(1, k)
    ix = a.task.eq("ICT") & a.state.eq("shown")
    a.loc[ix, ["display", "deck"]] = ["K", 1]
    a.loc[ix, "programmed"] = 1 / k
    d = observe(a, k)
    v = d[(d.task == "ICT") & d.state.eq("shown")]
    assert v.surprise.iloc[0] == pytest.approx(np.log2(k))
    assert v.surprise.iloc[1] == pytest.approx(np.log2((k + 1) / 2))
    assert v.exposure.iloc[-1] == len(v) - 1
    assert not d[d.state.ne("shown")].eligible.any()
    assert not d[d.trial == 1].eligible.any()
    if k == 3:
        m, changes, bank = history(v, k)
        assert len(bank) == len(changes) == len(v)
        assert np.isfinite(m["evidence2"])


def test_free_offers_ignore_forced_trials_and_lapses():
    d = pd.DataFrame(
        dict(
            condition=[1] * 12 + [2] * 18,
            deckchoice=[1] * 12 + [0] + [2] * 8 + [4] * 9,
            lapse=[0] * 12 + [1] + [0] * 17,
            trial_pair=[[1, 2]] * 12 + [[4, 2]] * 18,
        )
    )
    result = free_choices(d)
    assert result["preference"] == pytest.approx(9 / 17)
    assert result["early"] == 0 and result["late"] == 1 and result["slope"] > 0
    d.at[13, "trial_pair"] = [1, 2]
    with pytest.raises(ValueError):
        free_choices(d)


def test_matched_refits_preserve_linear_effect():
    rng = np.random.default_rng(92)
    d = pd.DataFrame(dict(run=np.repeat([1, 2], 28)))
    x = rng.normal(size=(len(d), 3))
    y = x @ np.ones(3)
    slopes = matched_slopes(d, x[:, :2], y, x[:, 2], rng)
    np.testing.assert_allclose(slopes, 1, atol=1e-9)


def test_separate_correlation_strength_from_slope():
    rng = np.random.default_rng(18)
    g = np.arange(12) < 5
    x = rng.normal(size=len(g))
    z = rng.normal(size=len(g))
    y = x + 0.3 * g + 1.2 * z + rng.normal(0, 0.01, len(x))
    d = pd.DataFrame(
        dict(
            ict_first=g,
            slope=y,
            AH_U=x,
            quiz=z,
            change=y,
            raw_slope=y,
            info_premium=y,
            point_premium=-y,
        )
    )
    a = adjust(d, ["quiz"])
    assert abs(a["interaction"]) < 0.05
    assert a["partial_r"] > 0.99
    r = next(order_correlations(d))
    assert r["assignments"] == 792
    assert r["r_delta"] == pytest.approx(
        np.corrcoef(x[g], y[g])[0, 1] - np.corrcoef(x[~g], y[~g])[0, 1]
    )


def test_orthogonal_surprise_and_history_order():
    rng = np.random.default_rng(42)
    d = pd.DataFrame(
        dict(
            trial=np.arange(40),
            exposure=rng.integers(0, 15, 40),
            deck=rng.integers(1, 4, 40),
            outcome=rng.choice(list("DKXZ"), 40),
            fd=rng.random(40),
            rt=rng.random(40),
            shift_pp=rng.random(40),
            p_prior=rng.uniform(0.07, 0.92, 40),
        )
    )
    d["surprise_bits"] = -np.log2(d.p_prior)
    y, proj = paired_targets(d, ICT)
    assert history_digest(d) != history_digest(d.iloc[::-1])
    np.testing.assert_allclose(y[:, :2].T @ y[:, -1], 0, atol=1e-9)
    np.testing.assert_allclose(y[:, 4] @ y[:, 3], 0, atol=1e-9)
    np.testing.assert_allclose(proj[-1] @ y[:, 0], 0, atol=1e-9)
