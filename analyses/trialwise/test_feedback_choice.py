"""Synthetic checks of held-out expression and forward deck transitions."""

import numpy as np
import pandas as pd
import pytest

from feedback_choice import ACT, ICT, association, expression


def test_only_separate_scans_train_point_decoders():
    rng = np.random.default_rng(727)
    blocks = {(task, i): rng.normal(size=(1, 30 + i, 55)) for task in (ACT, ICT) for i in (1, 2)}
    y = {i: rng.normal(size=(30 + i, 1)) for i in (1, 2)}
    a = expression(blocks, y, ACT, 1)
    b = expression(blocks, y, ICT, 1)
    y[1] *= -1
    np.testing.assert_allclose(expression(blocks, y, ACT, 1), a)
    assert not np.allclose(expression(blocks, y, ICT, 1), b)
    y[2] *= -1
    np.testing.assert_allclose(expression(blocks, y, ICT, 1), -b)


def test_choice_slope_and_boundaries():
    rng = np.random.default_rng(9)
    n = 80
    rows = pd.DataFrame(
        dict(
            deck=rng.integers(1, 4, n),
            trial=np.tile(np.arange(1, 41), 2),
            run=np.repeat([1, 2], 40),
            outcome=rng.integers(1, 5, n),
            exposure=rng.integers(0, 12, n),
            legacy_repeat=rng.integers(0, 2, n),
            rt=rng.normal(size=n),
            fd=rng.normal(size=n),
        )
    )
    rows["stay_next"] = (rows.deck == rows.deck.shift(-1)).astype(float)
    rows.loc[[14, 39, 79], "stay_next"] = np.nan
    rows = rows.drop(15)
    pred = rows.stay_next.fillna(0).to_numpy()
    model = association(rows, pred, ACT)
    assert model["slope"] == pytest.approx(100)
    assert model["pairs"] == 76
    for index in [14, 39, 79]:
        bad = rows.copy()
        bad.loc[index, "stay_next"] = 0
        with pytest.raises(ValueError, match="Transition"):
            association(bad, pred, ACT)
