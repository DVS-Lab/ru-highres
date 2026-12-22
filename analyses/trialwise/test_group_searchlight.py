"""Synthetic checks for template lookup and signed max-statistic inference."""

import numpy as np
import SimpleITK as sitk
from scipy.stats import ttest_1samp

from group_searchlight import corrected, flips, sample_ids, sign_search


def test_sampling_order_and_outside_fov():
    values = np.arange(5 * 4 * 3).reshape(5, 4, 3)
    image = sitk.GetImageFromArray(values.T.copy())
    image.SetSpacing((2, 2, 2))
    tr = sitk.TranslationTransform(3, (2.0, 0, 0))
    ids = sample_ids(image, image, tr)
    assert (ids[-1] == -1).all()
    np.testing.assert_array_equal(values.T.ravel()[ids[:-1]], values[1:])


def test_max_stat_with_missing_participants():
    rng = np.random.default_rng(927)
    x = rng.normal(size=(6, 12))
    x[0, 0] = np.nan
    x[:2, 1] = np.nan
    x[:, 2] = 0
    x[:, 3] += 8
    signs = flips(6)
    assert len(signs) == len(np.unique(signs, axis=0)) == 32
    n, y, t, null = sign_search(x, signs, 5, chunk=2)
    assert n[:2].tolist() == [5, 4] and np.isnan(t[1:3]).all()
    assert np.isclose(y[0], x[1:, 0].mean())
    ok = np.isfinite(t)
    ref = ttest_1samp(x[None, :, ok] * signs[:, :, None], 0.0, axis=1, nan_policy="omit").statistic
    np.testing.assert_allclose(t[ok], ref[0])
    np.testing.assert_allclose(null, np.abs(ref).max(axis=1))
    p = corrected(t, null)
    assert p[3] == 1 / 32 and np.isnan(p[1:3]).all()
    assert (corrected(t, np.maximum(null, 1000))[ok] == 1).all()


def test_sampled_flips_include_identity_once():
    s = flips(19)
    assert s.shape == (8192, 19) and (s[0] == 1).all()
    assert len(np.unique(s, axis=0)) == 8192
    np.testing.assert_array_equal(s, flips(19))
