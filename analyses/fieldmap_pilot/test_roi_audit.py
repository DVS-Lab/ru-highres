"""Small synthetic checks; no study assets or containers required."""

import nibabel as nib
import numpy as np
import pytest
import SimpleITK as sitk

from roi_audit import breakdown, map_rois, signals
from slab_support import hmc, support
from study_panels import slices


def test_attribution_does_not_count_a_voxel_twice():
    roi, first, second = np.array([[1, 1, 1, 1, 0], [0, 0, 1, 1, 0], [0, 1, 0, 1, 0]], dtype=bool)
    assert breakdown(roi, first, second) == {
        "total": 4,
        "bet_lost": 2,
        "afni_additional": 1,
        "final": 1,
    }


def test_pullback_order_and_template_specific_bridge():
    source = sitk.Image(10, 3, 2, sitk.sitkUInt8)
    source[6, 1, 0] = 1
    shift = sitk.TranslationTransform(3, (1.0, 0.0, 0.0))
    bridge = sitk.ScaleTransform(3, (2.0, 1.0, 1.0))
    result = map_rois({"dorsal": source, "accumbens": source}, source, [shift], bridge)
    # FSL: 2 * (x + 1) = 6. Already on 2009c: x + 1 = 6.
    assert np.argwhere(result["dorsal"]).tolist() == [[2, 1, 0]]
    assert np.argwhere(result["accumbens"]).tolist() == [[5, 1, 0]]


def test_streamed_tsnr_preserves_nifti_order_and_scaling(tmp_path):
    path = tmp_path / "series.nii.gz"
    data = np.zeros((2, 3, 4, 326), dtype=np.int16)
    data[0, 1, 3] = np.arange(326)
    data[1, 2, 0] = 4
    image = nib.Nifti1Image(data, np.eye(4))
    image.header.set_slope_inter(2, 5)
    nib.save(image, path)
    expected = 2 * np.arange(326) + 5
    actual = signals(path, data.any(axis=3))
    np.testing.assert_allclose(actual, [expected.mean() / expected.std(ddof=1), 0])


def test_panel_slices_use_losses_then_area():
    roi = np.zeros((3, 2, 9), dtype=bool)
    roi[:, :, 1] = True
    roi[:, 0, 2] = True
    roi[0, 0, 7] = True
    mask = roi.copy()
    assert slices(roi, mask) == (1, 7)
    mask[0, 0, 7] = False
    assert slices(roi, mask) == (7, 1)
    with pytest.raises(ValueError, match="two separated"):
        slices(roi[:, :, :3], mask[:, :, :3])


def test_slice_support_with_motion_and_oblique_affine(tmp_path):
    affine = np.array([[2, 0, 0, -8], [0, 2, 0, 0], [0, 0.5, 2, 5], [0, 0, 0, 1]])
    volume = nib.Nifti1Image(np.zeros((6, 6, 3)), affine)
    points = np.array([[2, -4, 5], [2, -4, 6], [2, -4, 10]])
    path = tmp_path / "motion.txt"
    path.write_text(
        "".join(
            f"Parameters: 1 0 0 0 1 0 0 0 1 0 0 {delta}\nFixedParameters: 0 0 0\n"
            for delta in (0, -2, 1)
        )
    )
    z, inside = support(points, volume, *hmc(path, 3))
    np.testing.assert_allclose(z, [[-0.5, 0, 2], [-1.5, -1, 1], [0, 0.5, 2.5]])
    assert inside.tolist() == [[True, True, True], [False, False, True], [True, True, False]]
    with pytest.raises(ValueError, match="ITK motion"):
        hmc(path, 4)
    with pytest.raises(ValueError, match="in-plane"):
        support(points + 100, volume, *hmc(path, 3))
