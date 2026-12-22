"""Synthetic tests of the common-label comparison."""

import numpy as np
import pandas as pd
import pytest

from manuscript_rsa import by_probability, verify


def test_programmed_bins_are_deck_specific_and_preserve_trials():
    table = pd.DataFrame(
        dict(
            deck=[1] * 4 + [3] * 5, run=[1] * 4 + [2] * 5, outcome=list("DKXZDKXZK"), legacy_level=4
        ),
        index=np.arange(9) + 4,
    )
    revised, counts = by_probability(table)
    assert revised.index.equals(table.index)
    assert table.legacy_level.eq(4).all()
    assert revised.legacy_level.tolist() == [4, 3, 2, 1, 2, 1, 4, 3, 1]
    assert counts.loc[2].tolist() == [2, 1, 1, 1]
    with pytest.raises(ValueError, match="Missing"):
        by_probability(table.iloc[1:])


def test_compare_by_participant_and_roi():
    table = pd.DataFrame(dict(subject=["a", "b"], roi="region", model="archive", value=[1.0, 2.0]))
    verify(table, "archive", table.iloc[::-1], ["value"])
    with pytest.raises(ValueError, match="mismatch"):
        verify(table, "archive", table.iloc[:1], ["value"])
    with pytest.raises(AssertionError):
        verify(table, "archive", table.assign(value=[2.0, 1.0]), ["value"])
