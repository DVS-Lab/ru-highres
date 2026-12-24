"""Spatial pooling cannot add out-of-mask tissue or change the ROI mean."""

import numpy as np
import pandas as pd
import pytest

from spatial_pooling import OFFSETS, ROIS, WIDTHS, pooling, summarize


def test_voxel_weighted_projection():
    xyz = np.array([[0, 0, 0], [1.76, 0, 0], [3.52, 0, 0], [0, 0, 3.6]])
    x = np.array([[1, 3, 9, 7], [8, 6, 3, 1]], float)
    project = pooling(xyz, 3, (0, 0, 0))
    np.testing.assert_allclose(project(x), [[2, 2, 9, 7], [7, 7, 3, 1]])
    np.testing.assert_allclose(
        pooling(xyz, 3, (0.5, 0, 0))(x), [[1, 6, 6, 7], [8, 4.5, 4.5, 1]]
    )


def test_detail_has_zero_mean_and_is_orthogonal_to_pooled_maps():
    rng = np.random.default_rng(1)
    xyz = np.indices((5, 6, 7)).reshape(3, -1).T * [1.758, 1.758, 1.8]
    x = rng.normal(size=(13, len(xyz)))
    for width in WIDTHS:
        for offset in OFFSETS:
            project = pooling(xyz, width, offset)
            y = project(x)
            np.testing.assert_allclose(x.mean(1), y.mean(1), atol=1e-12)
            np.testing.assert_allclose(project(x - y), 0, atol=1e-12)
            np.testing.assert_allclose((x - y) @ y.T, 0, atol=1e-12)


def test_summary_pairs_participants_before_regional_contrasts():
    rows = []
    for subject in range(4):
        for i, roi in enumerate(ROIS, 1):
            for method, weight in [
                ("unpooled", 1),
                ("pooled_2", 0.9),
                ("pooled_3", 0.6),
                ("detail_2", 0.1),
                ("detail_3", 0.4),
            ]:
                rows.append(
                    dict(
                        subject=subject,
                        roi=roi,
                        scale=method,
                        signal=i * weight * subject,
                    )
                )
    data = pd.DataFrame(rows).sample(frac=1, random_state=3)
    out = summarize(data)
    row = out.query(
        "roi == 'striatum_minus_hippocampus' and scale == 'unpooled_minus_3'"
    ).iloc[0]
    assert row.n == 4
    assert row["mean"] == pytest.approx(-1.2)
    assert row.above == 0
    with pytest.raises(ValueError):
        summarize(pd.concat([data, data]))
