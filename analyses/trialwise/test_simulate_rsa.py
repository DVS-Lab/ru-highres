"""Synthetic checks for reconstructed noise and full-cohort surrogate scoring."""

import numpy as np
from scipy import fft

from archive_noise import fit
from regional import contrasts
from simulate_rsa import phases, project, score


def test_phase_rotation_and_projection():
    rng = np.random.default_rng(873)
    x = rng.normal(size=(326, 10))
    y = rng.normal(size=(326, 23))
    w, residual, t, df = fit(y, x, np.eye(4, 10))
    assert df == 316
    np.testing.assert_allclose(w @ residual, 0, atol=1e-12)
    np.testing.assert_allclose(w @ y, t)
    z = phases(rng, 3, len(y))
    rotated = fft.irfft(fft.rfft(residual, axis=0)[None, :, :] * z[:, :, None], axis=1)
    np.testing.assert_allclose(project(w, residual, z), w @ rotated, atol=1e-12)
    np.testing.assert_allclose(rotated[0].T @ rotated[0], residual.T @ residual, atol=1e-10)
    np.testing.assert_allclose(
        abs(fft.rfft(rotated[1], axis=0)), abs(fft.rfft(residual, axis=0)), atol=1e-10
    )
    assert not np.allclose(rotated[1], rotated[0])


def test_surrogate_scoring_matches_single_participant():
    rng = np.random.default_rng(71)
    a, b = rng.normal(size=(2, 5, 2, 4, 130))
    result = score(a, b)
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        expected = contrasts(x, y)
        for j, method in enumerate(("pooled", "independent")):
            np.testing.assert_allclose(
                result[k, j, [0, 1, 2, 4]],
                [
                    expected[method + "_" + key]
                    for key in ("affective", "informative", "difference", "across")
                ],
            )
    np.testing.assert_allclose(result[:, 2], result[:, 0] - result[:, 1])
