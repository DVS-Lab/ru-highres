"""Synthetic checks for matched task histories and region-specific inclusion."""

import numpy as np
import pandas as pd
import pytest

from coverage_transfer import compare, regional_differences
from update_events import match, shifts


def test_update_before_filtering():
    raw = pd.DataFrame(
        dict(
            task="affective",
            run=[1, 1, 1, 2, 2],
            trial=[1, 2, 3, 1, 2],
            deck=[1, np.nan, 1, 1, 2],
            outcome=["1", None, "1", "1", "2"],
            exposure=[0, np.nan, 1, 2, 0],
            stay_next=[np.nan] * 3 + [0, np.nan],
        )
    )
    points = shifts(raw.iloc[::-1], "example", "affective")
    letters = shifts(
        raw.assign(task="informative", outcome=["D", None, "D", "D", "K"]),
        "example",
        "informative",
    )
    assert len(points) == 4
    np.testing.assert_allclose(points.shift_pp, letters.shift_pp)
    events = points.dropna(subset=["stay_next"]).drop(columns="shift_pp")
    result = match(points, events)
    assert result.shift_pp.iloc[0] < points.shift_pp.iloc[0]
    with pytest.raises(ValueError, match="Transition mismatch"):
        match(points, events.assign(stay_next=1))


def test_thresholds_and_pairing():
    frame = pd.DataFrame(
        dict(
            subject=list("abcd"),
            train="both",
            model="standard",
            coverage=[1.0, 0.85, 0.6, 0.2],
            voxels=[100, 85, 60, 20],
            programmed=[0.1, 0.2, 0.3, 0.4],
            shift_pp=[0.2, 0.3, 0.2, 0.1],
            programmed_minus_shift=[-0.1, -0.1, 0.1, 0.3],
        )
    )
    frame.loc[0, ["programmed", "programmed_minus_shift"]] = [0.15, -0.05]
    rsa = frame.assign(
        roi="anterior",
        model="programmed",
        independent_difference=[0.02, 0.01, -0.04, 0.03],
    )
    original = pd.concat(
        [frame.iloc[:2].assign(roi="anterior")]
        + [
            frame.assign(roi=roi, programmed_minus_shift=np.arange(4) * v)
            for roi, v in [("ventral", 0.1), ("dorsal", 0.025), ("posterior", -0.1)]
        ]
    ).iloc[::-1]
    table = compare(frame, original, rsa)
    assert table.query("model == 'rsa'").n.tolist() == [2, 3, 4]
    with pytest.raises(AssertionError):
        compare(frame.assign(programmed=0), original, rsa)
    pairs = regional_differences(frame, original)
    assert len(pairs) == 18
    assert pairs.query("contrast=='ventral_minus_dorsal'").n.tolist() == [4, 4, 4]
    ah = pairs.query("contrast=='ventral_minus_anterior'")
    assert ah.n.tolist() == [2, 3, 4]
    assert ah["mean"].iloc[0] == pytest.approx(0.125)
    assert (pairs.holm_any_pair >= pairs.p).all()
