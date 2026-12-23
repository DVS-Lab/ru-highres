"""Synthetic tests of clock reconstruction and study-wide exclusion."""

import numpy as np
import pandas as pd
import pytest
from scipy.io import savemat

from guessing_transfer import MEASURES
from revision_cohort import REGIONS, guess_summary, roster, select, shared_roster
from task_audit import audit_one, clock


def test_log_and_event_correspondence(tmp_path):
    log = tmp_path / "original.mat"
    second = tmp_path / "duplicate.mat"
    path = tmp_path / "events.tsv"
    records, events = [], []
    for i in range(40):
        d = i * 14.0
        records.append(
            dict(
                lapse=0,
                decisionphase_onset=d,
                feedback_onset=d + 7,
                ITI=6,
                ISI=4.5,
                deckorder=[1, 2, 3],
                deckchoice=1,
                choice=2,
            )
        )
        events.extend([(d, 1, "choice_deck_1", 1), (d + 7, 1, "feedback_2", 0)])
    savemat(log, {"data": records})
    second.write_bytes(log.read_bytes())
    frame = pd.DataFrame(
        events, columns=["onset", "duration", "trial_type", "response_time"]
    )
    frame.to_csv(path, sep="\t", index=False)
    summary = audit_one(log, second, path, "affective", 1)
    assert summary["trials"] == 40 and summary["duplicate_match"]
    assert summary["cue_fields"] == [] and summary["outcome_s"] == 1
    frame.loc[1, "onset"] += 0.25
    frame.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="Clock mismatch"):
        audit_one(log, second, path, "affective", 1)


@pytest.mark.parametrize("window,duration", [(2.5, 1.0), (1.5, 0.75)])
def test_clock_skips_misses_and_final_offset(window, duration):
    dt = window + 4.5 + duration + 6
    rows = pd.DataFrame(
        dict(
            decisionphase_onset=np.arange(4) * dt,
            feedback_onset=[
                window + 4.5,
                0,
                2 * dt + window + 4.5,
                3 * dt + window + 4.5,
            ],
            ISI=4.5,
            ITI=6,
            lapse=[0, 1, 0, 0],
        )
    )
    result = clock(rows)
    assert result["window_s"] == pytest.approx(window)
    assert result["outcome_s"] == pytest.approx(duration)
    assert result["usable_intervals"] == 2
    assert result["responses"] == 3


def test_one_roster_and_no_missing_region_silently_dropped():
    g = pd.DataFrame(
        [
            dict(
                subject=s,
                roi=k,
                coverage=(0.49 if s == "b" and k == "anterior" else 0.5),
            )
            for s in "abcd"
            for k in REGIONS
        ]
    )
    ids = roster(g)
    assert ids == set("acd")
    assert select(g, ids).groupby("roi").size().eq(3).all()
    with pytest.raises(ValueError, match="coverage"):
        roster(g.iloc[1:])
    with pytest.raises(ValueError, match="Incomplete"):
        select(g[g.subject != "c"], ids)
    both = pd.concat(
        [g.assign(mode=mode) for mode in ("mean", "pattern")], ignore_index=True
    )
    for metric in MEASURES:
        both[metric] = np.linspace(0.2, 0.8, len(both))
    results = guess_summary(both, ids)
    assert results.n.eq(3).all()
    assert results.query("metric=='held_out_auc'").reference.eq(0.5).all()
    with pytest.raises(ValueError, match="coverage"):
        guess_summary(both, set("abcd"))
    # b fails a single region, d was already excluded, e has no secondary scans.
    assert shared_roster(set("abce"), set("abcd"), both) == set("ace")
    with pytest.raises(ValueError, match="Incomplete"):
        shared_roster(set("abce"), set("abcd"), both.iloc[1:])
    with pytest.raises(ValueError, match="Inconsistent"):
        shared_roster(
            set("abce"),
            set("abcd"),
            both.assign(coverage=both.coverage.where(both["mode"] == "pattern", 1.0)),
        )
