"""Synthetic tests for matched source-run sensitivity analyses."""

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

from source_order import changes, order_for, order_test, get_cube  # noqa: E402
from source_trials import paired_slots, train  # noqa: E402
from source_schedule import shifted  # noqa: E402
from source_diagnostics import adjusted  # noqa: E402
from source_stability import split_slots, agreement  # noqa: E402
from motion_alignment import lag  # noqa: E402


def test_direction_and_order():
    v = changes(np.array([[[0.1, 0.2], [0.4, 0.1]], [[0.3, 0.4], [0.2, 0.7]]]))
    np.testing.assert_allclose(v["contrast"], [0.4, -0.4])
    np.testing.assert_allclose(v["sum_components"], [0.2, 0.2])
    d = pd.DataFrame(
        dict(task=["informative", "affective"] * 2, scan=[1, 2, 3, 4], run=[1, 1, 2, 2])
    )
    assert order_for(d.iloc[::-1]) == 0
    with pytest.raises(ValueError):
        order_for(d.assign(scan=1))
    a = order_test([1.0, 2.0, 3.0, 4.0], [True, True, False, False])
    assert a["assignments"] == 6 and a["assignment_p"] == pytest.approx(2 / 6)
    assert a["difference"] == -2


def test_paired_targets():
    z = pd.MultiIndex.from_product(
        [["x", "y"], ["first", "second"], ["affective", "informative"], [1, 2]],
        names=["subject", "source", "task", "run"],
    ).to_frame(index=False)
    z["adjusted"] = np.arange(len(z))
    v = get_cube(z.iloc[::-1], ["x", "y"])
    np.testing.assert_array_equal(v.ravel(), np.arange(16))
    with pytest.raises(ValueError):
        get_cube(z.iloc[:-1], ["x", "y"])


def test_matched_slots():
    a = pd.DataFrame(
        dict(trial=[1, 2, 3, 4], outcome=[1, 2, 3, 3], peak=[0.2, 0.8, 0.5, 0.2])
    )
    b = a.iloc[:3].copy()
    b.loc[0, "peak"] = 0.7
    np.testing.assert_array_equal(paired_slots([(a, None), (b, None)], True), [3])
    b.loc[0, "outcome"] = 3
    with pytest.raises(ValueError):
        paired_slots([(a, None), (b, None)])
    np.testing.assert_array_equal(shifted([1, 2, 3, 3], 1, True), [3, 2, 1, 3])
    np.testing.assert_array_equal(shifted([1, 2, 3, 3], 1, False), [3, 1, 2, 3])


def test_projection_and_splits():
    rng = np.random.default_rng(108)
    v = rng.normal(size=(30, 18))
    d = pd.DataFrame(
        dict(
            outcome=[1, 3] * 15,
            trial=np.arange(1, 31),
            RT=rng.uniform(size=30),
            ishigh=rng.integers(2, size=30),
            fd=rng.uniform(size=30),
            peak=rng.uniform(size=30),
            dv=rng.uniform(size=30),
        )
    )
    np.testing.assert_allclose(
        train(d, v, True),
        train(d, v + d.fd.values[:, None] * np.arange(18), True),
        atol=1e-10,
    )
    shifted_d = lag(d, 1)
    np.testing.assert_array_equal(shifted_d.outcome, d.outcome)
    np.testing.assert_array_equal(shifted_d.fd, np.roll(d.fd, 1))
    a, b = split_slots(d, rng)
    assert len(a) == len(b) == 14 and set(a).isdisjoint(b)
    scores = agreement(np.vstack([v[0], v[0], -v[0], -v[0]]))
    np.testing.assert_allclose(scores, [1, 1, 1, -1, -1, 2])
    cov = rng.normal(size=30)
    assert adjusted(2 + 3 * cov, cov)["estimate"] == pytest.approx(2.0)
