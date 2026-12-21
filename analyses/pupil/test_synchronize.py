"""Clock and sample-quality checks with synthetic traces only."""

import numpy as np
import pytest

from synchronize import cleaned, epochs, gaze_check, window


@pytest.mark.parametrize("hz", [250, 500])
def test_units_and_blink_buffer(hz):
    time = np.arange(hz * 8) / hz
    data = np.full((3, len(time)), 25.0)
    data[2, hz] = 0
    z = dict(time=time, samples=data, blinks=np.array([[4.0, 4.3]]))
    area, x = cleaned(z, hz, "PUPIL_AREA")
    diameter, _ = cleaned(z, hz, "PUPIL_DIAMETER")
    assert area[0] == 5 and diameter[0] == 25
    assert np.isnan(area[hz + hz // 10])
    assert np.isnan(x[4 * hz])
    assert np.isfinite(x[5 * hz])
    with pytest.raises(ValueError, match="units"):
        cleaned(z, hz, "unknown")


def test_window_preserves_gaps_and_vectorized_times():
    hz = 250
    time = np.arange(hz * 10) / hz
    keep = (time < 4) | (time >= 4.5)
    time = time[keep]
    x = np.ones_like(time)
    onsets = np.array([[4.0, 5.0], [2.0, 11.0]])
    values, coverage = window(time, x, onsets, 0, 1, hz)
    np.testing.assert_allclose(coverage, [[0.5, 1], [1, 0]])
    assert np.isnan(values[1, 1])
    assert values[0, 0] == 1


def test_feedback_baseline_and_missingness():
    time = np.arange(250 * 12) / 250
    x = np.ones_like(time)
    x[(time >= 2.5) & (time < 4.5)] = 1.4
    x[(time >= 7.5) & (time < 8)] = np.nan
    result = epochs(time, x, np.array([2.0, 8.0]), 250)
    assert result.usable.tolist() == [True, False]
    assert result.delta.iloc[0] == pytest.approx(0.4)
    assert np.isnan(result.delta.iloc[1])


def test_gaze_direction_and_missing_decks():
    hz = 250
    time = np.arange(hz * 80) / hz
    responses = np.arange(1, 61, 4)
    choices = np.tile([1, 2, 3], 5)
    gaze = np.zeros_like(time)
    for t, d in zip(responses, choices, strict=True):
        gaze[(time >= t - 0.3) & (time < t + 0.3)] = 4 - d
    assert gaze_check(time, gaze, responses, choices, hz) == pytest.approx(-1)
    assert np.isnan(gaze_check(time, gaze, responses, np.ones_like(choices), hz))
