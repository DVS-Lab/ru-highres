"""Timing, censoring and recovery checks using synthetic inputs only."""

import sys
from pathlib import Path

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

from gap_batches import batches  # noqa: E402
from gap_stage import validate_ix  # noqa: E402
from gap_estimate import whiten, events_at, gls, motion_design, reml_rho  # noqa: E402
from gap_support import intact  # noqa: E402
from gap_protocol import fsf  # noqa: E402


def test_design_interval(tmp_path):
    f = tmp_path / "design.fsf"
    f.write_text('# template\nset fmri(tr) "2.008"\nset fmri(npts) 200\n')
    assert fsf(f) == (2.008, 200)
    f.write_text(f.read_text() + "set fmri(tr) 2.0\n")
    with pytest.raises(ValueError):
        fsf(f)


@pytest.mark.parametrize("rho", [0.51, -0.3, 0.0])
def test_innovations(rho):
    t = np.array([0, 2, 3, 7, 8, 9, 11, 16])
    cov = rho ** np.abs(t[:, None] - t)
    w = whiten(np.eye(len(t)), rho, t)
    np.testing.assert_allclose(w @ cov @ w.T, np.eye(len(t)), atol=1e-12)
    with pytest.raises(ValueError):
        whiten(cov, rho, t[::-1])


def test_event_clock():
    ix = np.delete(np.arange(272), [5, 6, 9, 11, 100, 104])
    validate_ix(ix)
    with pytest.raises(ValueError):
        validate_ix(np.r_[ix[:3], ix[2:]])
    ev = pd.DataFrame(
        dict(
            onset=[7.0, 20.0, 49.0],
            duration=0.75,
            outcome=[1.0, 3.0, np.nan],
            choice_onset=[4.0, 18.0, 46.0],
            choice_duration=2.0,
        )
    )
    full = events_at(ev, np.arange(272), 2.0, 0.97)
    subset = events_at(ev, ix, 2.0, 0.97)
    np.testing.assert_allclose(full[ix], subset)
    assert subset.shape == (len(ix), 4)
    assert not np.allclose(subset, full[: len(ix)])
    assert intact(ix, ev.onset.values).tolist() == [False, False, True]
    m = np.zeros((len(ix), 6))
    m[:, 0] = ix * 0.1
    a, fd = motion_design(m, ix)
    np.testing.assert_allclose(fd[1:], 0.1)
    assert a.shape[1] == 25 and fd[0] == 0


def test_signal():
    rng = np.random.default_rng(205)
    ix = np.delete(np.arange(272), np.arange(12, 213, 7))
    x = rng.normal(size=(len(ix), 7))
    y = x @ np.arange(1.0, 8.0) + rng.normal(size=len(ix))
    shifted = y + x[:, 0] * 0.75
    b, _ = gls(np.column_stack([y, shifted]), x, ix, 2)
    np.testing.assert_allclose(b[:, 1] - b[:, 0], [0.75, 0.0], atol=1e-12)
    with pytest.raises(ValueError):
        gls(y[:, None], np.column_stack([x, x[:, 0]]), ix, 2)


def test_batch_boundaries():
    ix = np.delete(np.arange(122), [25, 29, 34])
    size, step = batches(ix, 40.0 * (ix // 20))
    np.testing.assert_array_equal(size, [20] * 4)
    np.testing.assert_allclose(step, 2.0)


def test_estimate_noise_with_lost_frames():
    rng = np.random.default_rng(10599)
    t = np.delete(np.arange(150), np.arange(5, 140, 6))
    x = rng.normal(size=(len(t), 40))
    cov = 0.36 ** np.abs(t[:, None] - t)
    noise = np.linalg.cholesky(cov) @ rng.normal(size=(len(t), 256))
    signal = x @ rng.normal(size=(x.shape[1], noise.shape[1]))
    assert reml_rho(x, noise + signal, t) == pytest.approx(0.36, abs=0.03)
