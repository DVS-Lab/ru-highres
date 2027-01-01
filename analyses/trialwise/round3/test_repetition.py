"""Synthetic tests for descriptive choice summaries."""

import numpy as np
import pandas as pd
import pytest

from repetition import measures, verify_eligibility


@pytest.mark.parametrize("k", [3, 4])
def test_deck_bins(k):
    rows = []
    for person in range(3):
        for game in ("ACT", "ICT"):
            for level in range(1, k + 1):
                for _ in range(1 + person):
                    rows.append(
                        dict(
                            person=person,
                            task=game,
                            eligible=True,
                            state="shown",
                            stay=int(person == 2 or level == 1),
                            points=level,
                            programmed=level / (6 if k == 3 else 10),
                        )
                    )
                rows.append(
                    dict(rows[-1], eligible=False, stay=np.nan, state="omission")
                )
    d = pd.DataFrame(rows)
    table = measures(d, k)
    np.testing.assert_allclose(
        table["mean"],
        [1 if k == 3 else 2 / 3]
        + [1 / 3] * (2 if k == 3 else 1)
        + [1]
        + [1 / 3] * (k - 1),
    )
    assert table.transitions.sum() == d.eligible.sum()
    with pytest.raises(ValueError, match="missing"):
        measures(d.assign(eligible=True), k)
    with pytest.raises(ValueError, match="Unexpected"):
        measures(d.assign(programmed=0.01), k)


def test_check_each_transition():
    # An omission is an answered choice but cannot supply the next feedback.
    d = pd.DataFrame(
        dict(
            person=[0] * 6,
            scan=[1, 1, 1, 1, 2, 2],
            trial=[1, 2, 3, 4, 1, 2],
            state=["shown", "omission", "shown", "shown", "shown", "miss"],
            deck=[1, 1, 1, 2, 2, np.nan],
            eligible=[True, False, True, False, False, False],
        )
    )
    verify_eligibility(d.iloc[::-1])
    for i in (1, 3, 4):
        wrong = d.copy()
        wrong.loc[[0, i], "eligible"] = [False, True]
        with pytest.raises(ValueError, match="eligibility"):
            verify_eligibility(wrong)
