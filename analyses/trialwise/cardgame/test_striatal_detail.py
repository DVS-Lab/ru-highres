"""Synthetic checks for the supplementary spatial contrast."""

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
from striatal_detail import effects, orient, paired, scales  # noqa: E402
from striatal_figure import select  # noqa: E402


def test_physical_pairs_align_after_reversing_training():
    forward, backward = orient(np.arange(8)[None, :])
    np.testing.assert_array_equal(forward, [[0, 1, 2, 3]])
    np.testing.assert_array_equal(backward, [[4, 6, 5, 7]])


def test_voxel_decomposition_not_prediction_subtraction():
    xyz = np.array([[0, 0, 0], [1.76, 0, 0], [3.52, 0, 0], [9, 0, 0]])
    x = np.random.default_rng(43).normal(size=(10, 4))
    levels = dict(scales({"a": x}, xyz))
    for width in [2, 3]:
        mean = levels[f"pool{width}"]["a"]
        detail = levels[f"detail{width}"]["a"]
        np.testing.assert_allclose(mean + detail, np.broadcast_to(x, mean.shape))
        np.testing.assert_allclose((mean * detail).sum(2), 0, atol=1e-12)
        np.testing.assert_allclose(detail[:, :, -1], 0, atol=1e-12)


def test_equal_opposite_effects_give_zero_contribution_difference():
    v = np.linspace(-0.05, -0.01, 19)
    values = effects(v, -v)
    np.testing.assert_allclose(values[:, 2], 2 * v)
    np.testing.assert_allclose(values[:, 3], 0)


def test_paired_score_order_and_contribution_sign():
    rng = np.random.default_rng(941)
    a = rng.normal(size=(19, 2, 2, 2))
    rows = [
        dict(
            subject=i,
            direction="both",
            roi=r,
            scale=s,
            U=a[i, j, k, 0],
            P=a[i, j, k, 1],
        )
        for i in range(19)
        for j, r in enumerate(["ventral", "dorsal"])
        for k, s in enumerate(["native", "pool3"])
    ]
    table = paired(
        pd.DataFrame(rows).sample(frac=1, random_state=1),
        ["U", "P"],
        [("loss", "native", "pool3")],
    )
    for i, key in enumerate(["U", "P"]):
        b = table[table.metric == key].set_index("region")
        v, d = (a[:, :, 0, i] - a[:, :, 1, i]).T
        for r, x in [("VS", v), ("DS", d), ("VS-DS", v - d), ("-VS-DS", -v - d)]:
            assert b.at[r, "mean"] == pytest.approx(x.mean())
            assert b.at[r, "positive"] == (x > 0).sum()
        for r in ("VS", "DS"):
            assert b.at[r, "max_two"] >= b.at[r, "flip"]


def test_reject_incomplete_figure():
    rows = pd.DataFrame(
        [
            dict(
                direction="both",
                region="VS",
                metric="U",
                comparison="native",
                n=19,
                mean=0.02,
                low=-0.04,
                high=0.08,
                p=0.6,
            )
        ]
    )
    with pytest.raises(ValueError, match="complete paired"):
        select(rows)


def test_figure_uses_paired_changes_at_both_widths():
    rows = []
    for region, factor in [("VS", 1), ("DS", -1), ("VS-DS", 2)]:
        for metric, sign in [("P", 1), ("U", -1), ("T", 2)]:
            for comparison, value in [
                ("native", 0.04),
                ("pool2", 0.03),
                ("pool3", 0.01),
                ("native-pool2", 0.01),
                ("native-pool3", 0.03),
                ("detail3", 0.07),
            ]:
                mean = factor * sign * value
                rows.append(
                    dict(
                        region=region,
                        direction="both",
                        metric=metric,
                        comparison=comparison,
                        n=19,
                        mean=mean,
                        low=mean - 0.02,
                        high=mean + 0.02,
                        p=0.5,
                    )
                )
    frame = pd.DataFrame(rows)
    selected = select(frame)
    assert len(selected) == 45
    assert selected.at[("VS-DS", "T", "native-pool2"), "low"] == pytest.approx(0.02)
    assert selected.at[("VS-DS", "T", "native-pool3"), "mean"] == pytest.approx(0.12)
    frame["comparison"] = frame.comparison.replace(
        {"native-pool2": "native-pool3", "native-pool3": "native-pool2"}
    )
    with pytest.raises(AssertionError):
        select(frame)
