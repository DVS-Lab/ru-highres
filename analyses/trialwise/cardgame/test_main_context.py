"""Synthetic chronology, target support and censoring checks."""

from itertools import product
from pathlib import Path
import sys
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

from main_context import assemble, comparisons, mean_person  # noqa: E402
from main_boundary import retained  # noqa: E402
from main_leverage import supported  # noqa: E402


def inputs():
    order = pd.Series({"a": True, "b": False})
    d = pd.DataFrame(
        product(order.index, ["ACT", "ICT"], [1, 2], [1, 2], ["ventral", "anterior"]),
        columns=["subject", "source", "i", "j", "roi"],
    )
    d["P"] = np.where(d.roi == "ventral", 0.25, 0.1)
    d["U"] = np.where(d.roi == "ventral", -0.05, 0.1)
    return d, order


def test_physical_scan_order():
    d, order = inputs()
    q = assemble(d.iloc[::-1], order)
    check = q.query("source=='ACT' and i==1 and j==2").set_index("subject")
    assert check.loc["a", "pair"] == 14 and check.loc["b", "pair"] == 23
    assert list(q.groupby("subject").forward.sum()) == [4, 4]
    np.testing.assert_allclose(q.D, 0.30)
    q["D"] = q.pair
    edges = comparisons(q, order)
    np.testing.assert_allclose(edges["adjacent"].D, 23)
    np.testing.assert_allclose(edges["adjacent_minus_far"].D, 9)
    np.testing.assert_allclose(edges["forward_difference"].D, 0)
    np.testing.assert_allclose(mean_person(q, order).D, 20.75)
    with pytest.raises(ValueError):
        assemble(d.iloc[:-1], order)


def test_reduced_support():
    d, order = inputs()
    q = assemble(d, order)
    df = pd.DataFrame(
        dict(
            subject=["a", "a", "b", "b"],
            run=[1, 2, 1, 2],
            programmed_fragile=[0, 1, 0, 0],
        )
    )
    x = supported(q, df)
    assert x.groupby("subject").size().to_dict() == {"a": 4, "b": 8}
    assert x.query("subject=='a' and source=='ICT'").i.eq(1).all()
    assert x.query("subject=='a' and source=='ACT'").j.eq(1).all()
    with pytest.raises(ValueError):
        supported(q, df.assign(programmed_fragile=1))


def test_equal_deletions():
    trials = np.delete(np.arange(1, 41), [2, 5, 8, 24])
    d = pd.DataFrame(dict(trial=trials, scan=2, fd=0.0))
    rng = np.random.default_rng(122)
    first = retained(d, "start_10", rng)
    later = retained(d, "later_10", rng)
    assert len(first) == len(later) == 29
    assert (trials[first] > 10).all()
    assert set(trials[trials <= 10]) <= set(trials[later])
    assert len(retained(d.assign(scan=1), "start_10", rng)) == len(trials)
    np.testing.assert_array_equal(retained(d.assign(scan=1), "allstart_10", rng), first)
    with pytest.raises(ValueError):
        retained(d.iloc[::-1], "start_5", rng)
