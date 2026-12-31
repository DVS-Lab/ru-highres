"""Synthetic calibration of signed uncertainty scores and cross-run analyses."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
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
from bonus_value import bonus_values  # noqa: E402
from feedback import annotate  # noqa: E402
from information_levels import add_frequency  # noqa: E402
from quiz_group import flips  # noqa: E402
from quiz_outcomes import ICT, A, timeline, labels, design_values, regional, unit  # noqa: E402
from quiz_replay import signals  # noqa: E402


def example():
    rng = np.random.default_rng(234)
    runs = [
        [
            dict(
                deck=int(rng.integers(1, 4)),
                outcome=rng.choice(list("DKXZ")),
                trial=i + 1,
                run=j,
                fd=rng.random(),
                rt=rng.random(),
            )
            for i in range(40)
        ]
        for j in (1, 2)
    ]
    raw = annotate(runs, ICT)
    return add_frequency(raw.join(bonus_values(raw)))


def test_signed_quiz_is_not_unsigned_update():
    d = example()
    v = timeline(d)
    assert v.prior_entropy.iloc[0] == pytest.approx(1)
    np.testing.assert_allclose(v.prior_entropy[1:], v.post_entropy[:-1])
    assert v.Q.min() < 0 < v.Q.max() and v.U.min() >= 0
    assert v.Q.sum() == pytest.approx(1 - v.post_entropy.iloc[-1])
    letters = np.array([list("DKXZ").index(x) for x in d.outcome])
    out = signals(d.deck.to_numpy(int) - 1, letters[None, :])
    np.testing.assert_allclose(out[0], v[["Q", "S", "U", "P"]], atol=1e-10)


def test_constant_nuisance_and_residualization():
    d = example()
    v = timeline(d).iloc[:40].copy()
    v["novel"] = 0
    cols, diag = labels(d.iloc[:40], v)
    check = design_values(cols["Q"][1], v)
    assert diag["constant_novel"] == 1
    assert not check[:, -2].any()
    for key in ("S", "U", "P"):
        assert abs(cols["Q_net"][0] @ cols[key][0]) < 1e-10
    v["Q"] = 0
    with pytest.raises(ValueError, match="Constant primary"):
        design_values(cols["Q"][1], v)


@pytest.mark.parametrize("polarity", [1, -1])
def test_signed_transfer_and_stable_within_run_prediction(polarity):
    rng = np.random.default_rng(21)
    d = example()
    v = timeline(d)
    labs, images, values = {}, {}, {}
    vec = rng.normal(size=70)
    for j in [1, 2]:
        a = unit(np.arange(40) - 19.5)
        labs[A, j] = (a[:, None], (np.eye(40) - np.ones((40, 40)) / 40)[None])
        values[j] = v[d.run == j]
        targets, _ = labels(d[d.run == j], values[j])
        names = list(targets)
        labs[ICT, j] = (
            np.column_stack([targets[k][0] for k in names]),
            np.stack([targets[k][1] for k in names]),
        )
        for task, z in [(A, a), (ICT, polarity * targets["Q"][0])]:
            images[task, j] = np.outer(z, vec) + rng.normal(size=(40, len(vec))) * 0.002
    rows, cross, _ = regional(images, labs, values, names)
    assert (polarity * cross[:, 0] > 0.9).all()
    assert rows[1]["Q"] > 0.9


def test_exact_participant_flips():
    rng = np.random.default_rng(6)
    v = rng.normal(size=(6, 4, 2))
    p, m = flips(v)
    full = np.array(list(product([-1, 1], repeat=6)))
    z = v / np.linalg.norm(v, axis=0)
    samples = abs(np.einsum("ai,ijk->ajk", full, z))
    np.testing.assert_allclose(p, (samples >= abs(z.sum(0)) - 1e-10).mean(0))
    np.testing.assert_allclose(
        m, (samples.max(1, keepdims=True) >= abs(z.sum(0)) - 1e-10).mean(0)
    )
