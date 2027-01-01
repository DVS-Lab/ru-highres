"""Synthetic tests for trial estimates, spatial support, TFCE and peak reporting."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from scipy.stats import ttest_1samp

here = Path(__file__).resolve().parent
sys.path[:0] = [
    str(p)
    for p in (
        here,
        here.parent,
        here.parent / "pass2",
        here.parent / "cardgame",
        here.parent / "followup",
        here.parents[1] / "fieldmap_pilot",
        here.parents[1] / "pupil",
    )
]
from group_searchlight import flips  # noqa: E402
from slab import A, ICT, align, combine, main_weights, money_weights, smooth  # noqa: E402
from slab_tfce import enhancer, inference, peaks  # noqa: E402


def test_slopes_and_within_person_difference():
    rng = np.random.default_rng(116)
    trial = np.arange(1, 41)
    d = pd.DataFrame(
        dict(
            trial=trial,
            points=rng.integers(1, 5, 40),
            outcome=rng.choice(list("DKXZ"), 40),
            deck=rng.integers(1, 4, 40),
            exposure=rng.integers(0, 12, 40),
            rt=rng.random(40),
            surprise_bits=rng.uniform(0, 4, 40),
        )
    )
    values = rng.normal(size=(len(d), 8))
    for task, target in [(A, d.points), (ICT, -d.surprise_bits)]:
        z = (target - target.mean()) / target.std(ddof=0)
        terms = [
            np.ones(len(d)),
            z,
            trial,
            trial**2,
            d.rt,
            np.log1p(d.exposure),
            pd.get_dummies(d.deck, drop_first=True, dtype=float),
        ]
        if task == ICT:
            terms.append(pd.get_dummies(d.outcome, drop_first=True, dtype=float))
        beta = np.linalg.lstsq(np.column_stack(terms), values, rcond=None)[0]
        estimated = main_weights(d, task) @ values
        np.testing.assert_allclose(estimated[0], values.mean(0))
        np.testing.assert_allclose(estimated[1], beta[1])
    a, b = rng.normal(size=(2, 2, 2, 8))
    v = combine({A: a, ICT: b})
    np.testing.assert_allclose(v[[0, 3]], a.mean(0))
    np.testing.assert_allclose(v[[1, 4]], b.mean(0))
    np.testing.assert_allclose(v[2], v[0] - v[1])
    d["outcome"] = rng.integers(1, 4, 40)
    d = d.drop([4, 18, 32])
    y = d.outcome.to_numpy() * 1.2 + 0.01 * d.trial.to_numpy() ** 2
    np.testing.assert_allclose(money_weights(d) @ y, [2.4])


def test_alignment_constant_at_edge_and_no_expansion():
    support = np.zeros((6, 7, 4), bool)
    support[1:4, 2:6, 1:4] = True
    ref = sitk.GetImageFromArray(np.ones_like(support.T, float))
    ref.SetSpacing((2, 2, 2))
    y = np.array([3.0, -5.0])[:, None] * np.ones((2, support.sum()))
    moved = align(y, support, ref, ref, sitk.TranslationTransform(3, (1.6, 0.0, 0.0)))
    expected = np.roll(support, -1, axis=0)
    np.testing.assert_array_equal(np.isfinite(moved[0]), expected)
    np.testing.assert_allclose(moved[:, expected], y)
    np.testing.assert_allclose(smooth(moved, expected), y)


def reference(t, mask):
    """Deliberately slow independent height-by-height exact integral."""
    result = np.zeros_like(t, dtype=float)
    for s in (-1, 1):
        low = 0
        for high in np.unique((s * t)[s * t > 0]):
            a = np.zeros_like(mask)
            a[mask] = s * t >= high
            labels, _ = ndimage.label(a, np.ones((3, 3, 3)))
            n = np.bincount(labels.ravel())
            n[0] = 0
            result += np.sqrt(n[labels[mask]]) * (high**3 - low**3) / 3
            low = high
    return result


def test_exact_tfce_signs_plateaus_and_bridges():
    rng = np.random.default_rng(72)
    for shape in ((1, 1, 1), (6, 7, 3), (6, 3, 1)):
        mask = rng.random(shape) > 0.25
        mask.flat[0] = True
        score = enhancer(mask)
        for t in (
            np.zeros(mask.sum()),
            rng.normal(size=mask.sum()),
            rng.integers(-5, 6, mask.sum()),
        ):
            np.testing.assert_allclose(score(t), reference(t, mask))
            np.testing.assert_allclose(score(t), score(-t))


def test_permutations_against_exhaustive_direct_reference():
    rng = np.random.default_rng(313)
    mask = rng.random((2, 3, 3)) > 0.3
    x = rng.normal(size=(6, mask.sum()))
    x[:, 0] -= 4
    stats = ttest_1samp(flips(6)[:, :, None] * x[None, :, :], 0, axis=1).statistic
    scores = np.stack([reference(row, mask) for row in stats])
    null = scores.max(1)
    p = np.mean(null[:, None] >= scores[0][None, :] - 1e-10, axis=0)
    got = inference(x, mask, 2)
    for actual, expected in zip(got, (stats[0], scores[0], p, null), strict=True):
        np.testing.assert_allclose(actual, expected)
    assert got[2][0] == 1 / 32


def test_peak_components_direction_ties_and_threshold():
    mask = np.ones((7, 1, 1), bool)
    t = np.array([1.0, 1.0, -1.0, -2.0, 3.0, 4.0, 3.0])
    score = np.array([5.0, 5.0, 8.0, 8.0, 1.0, 4.0, 3.0])
    p = np.array([0.05, 0.04, 0.03, 0.01, 0.5, 0.02, 0.02])
    got = peaks(mask, np.eye(4), t, score, p, t / 4)
    assert [item["x"] for item in got] == [3, 0, 5]
    assert [item["sign"] for item in got] == ["negative", "positive", "positive"]
    assert [item["voxels"] for item in got] == [2, 2, 2]
    assert not peaks(mask, np.eye(4), t, score, np.ones_like(p), t / 4)


def test_aggregate_slices_orientation_threshold_and_empty_map(tmp_path):
    import nibabel as nib
    from group_searchlight import SPACE, template
    from slab import NAMES
    from slab_figure import extract, slices

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-2, -4, -12]
    support = np.ones((3, 5, 10), bool)
    support[0, 0, :] = False
    assert len(slices(support, [])) == 6

    def save(name, x):
        nib.save(nib.Nifti1Image(x.astype(float), affine), tmp_path / name)

    save(template(tmp_path), support)
    save(f"tpl-{SPACE}_res-02_T1w.nii.gz", support)
    rows = []
    for k, name in enumerate(NAMES):
        t = np.where(support, 2.0, np.nan)
        p = np.where(support, 0.7, np.nan)
        picked = k < 5
        if picked:
            t[1, 2, k] = -4
            p[1, 2, k] = 0.05
        save(f"{name}_t.nii.gz", t)
        save(f"{name}_p_fwe.nii.gz", p)
        rows.append(
            dict(
                contrast=name,
                n=19 if picked else 17,
                mask_voxels=support.sum(),
                positive_voxels=0,
                negative_voxels=int(picked),
                components=int(picked),
                x=0,
                y=0,
                z=-12 + 2 * k,
                t=-4,
                p_fwe=0.05,
            )
        )
    (tmp_path / "export").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "export/slab_peaks.csv", index=False)
    output = tmp_path / "view.npz"
    extract(tmp_path, tmp_path, output)
    with np.load(output) as data:
        assert data["shown"].shape == (6, 3, 5, 6)
        np.testing.assert_array_equal(data["counts"], [1, 1, 1, 1, 1, 0])
        np.testing.assert_array_equal(data["z"][:5], [-12, -10, -8, -6, -4])
        assert (data["shown"] == -4).sum() == 5
        assert not (data["shown"] > 0).any()
