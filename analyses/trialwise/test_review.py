"""Synthetic alignment, cross-game matrix and sensitivity checks."""

import numpy as np
import pandas as pd
import pytest

from feedback import annotate
from pilot import MOTION
from regional import contrasts
from review_nuisance import variants
from review_rsa import matrices
from review_summary import REGION_NAMES, compare
from stay_events import transitions


def test_transitions():
    def run(r, pairs):
        return [
            dict(task="informative", run=r, trial=i, deck=d, outcome=y, rt=0.5)
            for i, (d, y) in enumerate(pairs, 1)
        ]

    rows = annotate(
        [
            run(1, [(3, "K"), (3, "X"), (None, None), (2, "Z"), (1, "D")]),
            run(2, [(1, "D"), (1, "X")]),
        ],
        "informative",
    )
    paired = transitions(rows, "example", True, True)
    assert paired.trial.tolist() == [1, 4, 1]
    assert paired.programmed.tolist() == [1, 4, 4]
    assert paired.stay_next.tolist() == [1, 0, 1]
    assert paired.previous.tolist() == ["start"] * 3
    rows.loc[0, "stay_next"] = 0
    with pytest.raises(ValueError, match="direction"):
        transitions(rows, "example", True, True)


def test_matrix_orientation_and_contrasts():
    rng = np.random.default_rng(94)
    a, b = rng.normal(size=(2, 2, 4, 20))
    m = matrices(a, b)
    assert not np.allclose(m["independent"], m["independent"].T)
    assert m["independent"][2, 5] == pytest.approx(np.corrcoef(a[0, 2], b[1, 1])[0, 1])
    orig = contrasts(a, b)
    for name, c in m.items():
        across = (c[:4, 4:].mean() + c[4:, :4].mean()) / 2
        off = ~np.eye(4, dtype=bool)
        assert orig[name + "_across"] == pytest.approx(across)
        assert orig[name + "_affective"] == pytest.approx(
            c[:4, :4][off].mean() - across
        )
        assert orig[name + "_informative"] == pytest.approx(
            c[4:, 4:][off].mean() - across
        )


def test_matched_subjects():
    rng = np.random.default_rng(482)
    data = []
    for k in range(6):
        for name in REGION_NAMES:
            if (k == 0 and name == "anterior") or (k == 1 and name == "V1V2"):
                continue
            a, b = rng.normal(size=(2, 2, 4, 25))
            d = contrasts(a, b)
            d["pooled_average"] = (d["pooled_affective"] + d["pooled_informative"]) / 2
            data.append(dict(subject=k, roi=name, **d))
    g = pd.DataFrame(data).sample(frac=1, random_state=35)
    result = compare(g, "test", "test")
    r = result.query(
        "mode=='independent' & metric=='difference' & roi=='anterior_minus_V1V2'"
    ).iloc[0]
    by_id = g.pivot(index="subject", columns="roi", values="independent_difference")
    assert r.n == 4
    assert r["mean"] == pytest.approx((by_id.anterior - by_id.V1V2).mean())
    assert r.p <= r.holm_eight <= 1


def test_motion_terms():
    x = pd.DataFrame(np.arange(30).reshape(5, 6), columns=MOTION)
    x["motion_outlier00"] = [0, 0, 1, 0, 0]
    x["non_steady_state_outlier00"] = [1, 0, 0, 0, 0]
    m = dict(variants(x))
    np.testing.assert_array_equal(m["standard"], x)
    assert m["motion24"].shape == (5, 26)
    np.testing.assert_array_equal(m["motion24"][0, 8:14], 0)
    np.testing.assert_array_equal(m["motion24"][1:, 8:14], 6)
    np.testing.assert_array_equal(
        m["without_spikes"], x.drop(columns="motion_outlier00")
    )
