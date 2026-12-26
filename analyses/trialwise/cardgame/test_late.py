"""Synthetic checks of the late-pair controls."""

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
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]
from late_models import clean, physical, targets, act_frame  # noqa: E402
from late_surprise import matched, draw_scores, norm  # noqa: E402
from late_behavior import trends  # noqa: E402
from late_letters import features  # noqa: E402
from searchlight import predict  # noqa: E402
from transfer import A  # noqa: E402


def test_pair_labels():
    assert physical(True).tolist() == [12, 14, 23, 34, 12, 23, 14, 34]
    assert physical(False).tolist() == [12, 23, 14, 34, 12, 14, 23, 34]


def test_repetition_history():
    d = pd.DataFrame(
        dict(
            run=[1, 1, 2, 2],
            deck=[1, 2, 2, 2],
            outcome=["X", "X", "X", "X"],
            exposure=[0, 0, 1, 2],
            surprise_bits=np.log2([4, 4, 2.5, 2]),
        )
    )
    z = features(d)
    np.testing.assert_allclose(z.local, [0, 0, 0, 1])
    np.testing.assert_allclose(z.letter, [0, 1, 0, 1])
    np.testing.assert_allclose(z.matches, np.log2([1, 1, 2, 3]))
    with pytest.raises(AssertionError):
        features(d.assign(surprise_bits=2))


def test_reference_and_future_choices():
    f = pd.DataFrame(
        dict(
            run=1,
            trial=[1, 2, 4, 5],
            points=[1, 4, 4, 3],
            deck=[2, 2, 3, 2],
            stay_next=[1, np.nan, 0, np.nan],
        )
    )
    z = act_frame(f)
    assert z.past.tolist() == [2.5, 1, 2.5, 3]
    f.loc[3, "points"] = 1
    np.testing.assert_allclose(z.past, act_frame(f).past)


def test_innovation_geometry_and_direct_refits():
    rng = np.random.default_rng(15)
    a, b = [rng.normal(size=(1, n, 24)) for n in [31, 33]]
    qa, q = [clean(np.eye(n), [np.ones(n), np.arange(n)]) for n in [31, 33]]
    points = norm(qa @ rng.normal(size=(31, 1)))
    y = norm(q @ rng.normal(size=(33, 2)))
    s = norm(q @ rng.normal(size=33) + y[:, 0] - 2 * y[:, 1])
    z = matched(q, y, s, rng, 8)
    np.testing.assert_allclose(q @ z, z, atol=1e-10)
    np.testing.assert_allclose(z[:, 0], s)
    estimates = draw_scores([a, b], q, (points, qa), y, z)
    k = np.array([24])

    def direct(v, nuisance):
        proj = clean(q, nuisance)
        target = targets(proj, [v])[0]
        f = norm(proj @ predict(a, b, points, k)[0])
        r = norm(qa @ predict(b, a, target, k)[0])
        return (np.sum(f * target) + np.sum(r * points)) / 2

    for i, t in enumerate(z.T):
        p, u = y.T
        assert estimates["surprise"][i] == pytest.approx(direct(t, []))
        assert estimates["remove_S"][i] == pytest.approx(
            direct(p, [t]) - direct(u, [t])
        )
        assert estimates["strict"][i] == pytest.approx(
            direct(p, [u, t]) - direct(u, [p, t])
        )


def test_outcome_trends_recover_signal():
    rng = np.random.default_rng(31)
    d = pd.DataFrame(
        dict(
            trial=np.arange(1, 41),
            rt=rng.random(40),
            fd=rng.random(40),
            deck=rng.integers(1, 4, 40),
            points=rng.integers(1, 5, 40),
        )
    )
    d["outcome"] = d.points
    d["exposure"] = d.groupby("deck").cumcount()
    y = (
        0.3 * d.points
        - 0.5 * np.log2(1 + d.groupby(["deck", "outcome"]).cumcount())
        + 0.2 * d.trial / 39
    )
    z = trends(d, y.to_numpy(), A)
    assert z["repeat"] == pytest.approx(-0.5)
    assert z["time"] == pytest.approx(0.2)
    assert z["intensity"] == pytest.approx(0.3)
