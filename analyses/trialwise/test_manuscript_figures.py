"""Synthetic participant pairing, nuisance columns and figure safeguards."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_rel

from manuscript_audit import centered, check_events, historical
from manuscript_stats import combine, contrast_rows, holm, REGIONS


def sample():
    entries = []
    for n in range(4):
        for roi in REGIONS:
            for k, (train, test) in enumerate(
                [("affective", "informative"), ("informative", "affective")]
            ):
                for target in ["programmed", "shift_pp"]:
                    value = n * 0.02 + k * 0.01
                    if target == "programmed":
                        value += (n + 1) * 0.01 * (REGIONS.index(roi) + 1)
                    entries.append(
                        dict(
                            subject=f"case{n}",
                            roi=roi,
                            train_task=train,
                            test_task=test,
                            information=target,
                            r=value,
                            auc=value + 0.5,
                        )
                    )
    rows = pd.DataFrame(entries)
    return rows, rows[["subject", "roi"]].drop_duplicates()


def test_difference_and_regional_interaction_are_paired():
    rows, index = sample()
    scores = combine(rows.sample(frac=1, random_state=123), index)
    both = scores["r", "both"]
    assert both.loc[("case2", "ventral"), "shift_pp"] == pytest.approx(0.045)
    out = contrast_rows(both, "r", "standard", ["difference"])
    assert out[-1]["n"] == 4
    assert out[-1]["mean"] == pytest.approx(0.025)
    diff = both.difference.unstack("roi")
    assert out[-1]["t"] == pytest.approx(ttest_rel(diff.ventral, diff.dorsal).statistic)
    binary = contrast_rows(scores["auc", "both"], "auc", "standard", ["programmed", "difference"])
    assert binary[0]["reference"] == 0.5 and binary[-1]["reference"] == 0


def test_no_partial_or_duplicate_transfer_pairs():
    rows, index = sample()
    for bad in [
        rows.iloc[1:],
        pd.concat([rows, rows.iloc[:1]]),
        rows.assign(test_task="affective"),
    ]:
        with pytest.raises(ValueError):
            combine(bad, index)
    np.testing.assert_allclose(holm([0.2, 0.01, 0.015, 0.9]), [0.4, 0.04, 0.045, 0.9])


def test_old_confounds_and_scale():
    extra = ["cosine00", "non_steady_state_outlier00", "motion_outlier00"]
    names, components = historical(extra)
    assert names[:2] == extra[:2] and extra[-1] not in names
    assert names[-7:-1] == components and names[-1] == "framewise_displacement"
    data = np.array([[3.0, 5.0], [2.0, 4.0], [1.0, 0.0]])
    np.testing.assert_allclose(centered(data).mean(0), 0)
    np.testing.assert_allclose(centered(data, True).std(0), 1)
    with pytest.raises(ValueError, match="Constant"):
        centered(np.ones((3, 1)), True)


def test_choice_confirmation_and_miss():
    log = [dict(deckchoice=1, choice=3, feedback_onset=8, RT=0.6)] * 39 + [dict(deckchoice=0)]
    trials = pd.DataFrame(
        dict(deck=1, outcome=["3"] * 39 + [None], onset=8, choice_duration=[1.35] * 39 + [3.25])
    )
    assert check_events(trials, log) == 39
    trials.loc[0, "choice_duration"] = 0.6
    with pytest.raises(AssertionError):
        check_events(trials, log)
