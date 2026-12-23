"""Synthetic checks for separating slab edges from thresholding."""

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from film_coverage import counts, field_of_view, film


def test_slab_uses_geometry_not_native_mask_intensity():
    native = sitk.Image([3, 2, 2], sitk.sitkUInt8)
    target = sitk.Image([3, 2, 5], sitk.sitkUInt8)
    transform = sitk.TranslationTransform(3, (0, 0, -1))
    slab = field_of_view(native, target, transform)
    np.testing.assert_array_equal(slab.sum(axis=(0, 1)), [0, 6, 6, 0, 0])


def test_fitted_support_and_logged_threshold(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "stats").mkdir()
    log = tmp_path / "logs/feat3_stats"
    log.write_text("film_gls --thr=0 --sa\n")
    (tmp_path / "absbrainthresh.txt").write_text("0\n")
    slab, prep, supplied, fitted = [
        np.arange(8).reshape(2, 2, 2) < n for n in (7, 6, 5, 4)
    ]
    for name, data in [
        ("mask", supplied),
        ("nonpositive", prep & ~supplied),
        ("stats/sigmasquareds", fitted),
    ]:
        ref = nib.Nifti1Image(data.astype("u1"), np.eye(4))
        nib.save(ref, tmp_path / f"{name}.nii.gz")
    result = counts((slab, prep, *film(tmp_path, ref, prep)))
    assert result["in_slab_not_prepped"] == 1
    assert result["lost_before_film"] == result["lost_at_film"] == 1
    assert result["total"] == 8 and result["fitted"] == 4
    log.write_text("film_gls --thr=0.1 --sa\n")
    with pytest.raises(ValueError, match="threshold"):
        film(tmp_path, ref, prep)
