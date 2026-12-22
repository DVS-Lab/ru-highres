"""Synthetic bidirectional transfer checks with unequal run lengths."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import cross_task as ct
from information_levels import add_frequency
from transfer_qc import sensitivity
from ventral_transfer import summarize


def test_participant_paired_contrast_and_directions():
    rng = np.random.default_rng(351)
    values = rng.normal(size=(7, 2, 2, 2))
    values[:, :, 0, 0] = values[:, :, 1, 0] + 0.23
    result = summarize(values, "test", "sample")
    row = result.query(
        "train_task == 'both' and information == 'programmed_minus_shift' and metric == 'r'"
    ).iloc[0]
    assert row.n == 7 and row.above_reference == 7
    np.testing.assert_allclose([row["mean"], row.low, row.high], 0.23)
    auc = result.query(
        "train_task == 'both' and information == 'programmed' and metric == 'auc'"
    ).iloc[0]
    assert auc["mean"] == pytest.approx(values[:, :, 0, 1].mean())


def synthetic():
    rng = np.random.default_rng(77)
    affine = np.diag([2, 2, 2, 1.0])
    mask = np.ones((5, 5, 5), bool)
    axis = rng.normal(size=(mask.sum(), 1))
    patterns, outcomes = {}, {}
    for k, task in enumerate([ct.ACT, ct.ICT]):
        for r in (1, 2):
            n = 35 + k + 2 * r
            levels = rng.permutation(np.arange(n) % 4 + 1)
            rows = pd.DataFrame(
                dict(
                    trial=np.arange(1, n + 1),
                    exposure=rng.integers(0, 18, n),
                    deck=rng.integers(1, 4, n),
                    fd=rng.random(n),
                    rt=rng.random(n),
                    scan=2 * r - k,
                    points=levels,
                    outcome=rng.choice(list("DKXZ"), n),
                )
            )
            y = levels if k == 0 else add_frequency(rows).programmed.to_numpy() * 10
            # Opposite mappings: larger updates correspond to less likely outcomes.
            rows["shift_pp"] = 5 - y
            outcomes[task, r] = ct.labels(rows, task)
            patterns[task, r] = axis * y[None] + rng.normal(size=(1, n))
    return patterns, outcomes, mask, affine


def test_transfer_folds_are_signed_and_independent():
    patterns, outcomes, mask, _ = synthetic()
    ids = np.arange(mask.sum())[None]
    scored = ct.score_ids(patterns, outcomes, ids)[0]
    assert scored.shape == (2, 4, 2, 2)
    assert np.all(scored[:, :, 0] > 0.999)
    assert np.all(scored[:, :, 1] < 0.001)
    assert np.all(scored[:, :, 1, 0] < -0.999)
    # Flip just one test run. Other run pairs must not change.
    patterns[ct.ICT, 2] *= -1
    changed = ct.score_ids(patterns, outcomes, ids)[0]
    np.testing.assert_allclose(changed[0, [0, 2]], scored[0, [0, 2]])
    np.testing.assert_allclose(changed[1, :2], scored[1, :2])
    assert (changed[0, [1, 3], 0, 0] < -0.999).all()
    assert (changed[1, 2:, 0, 0] < -0.999).all()


def test_auc_ties_and_median():
    scores = np.array([2, 2, 4, 7, 7, 10])[:, None]
    high = np.array([[0, 1, 0, 1, 1, 1], [1, 0, 1, 0, 0, 0]]).T.astype(bool)
    np.testing.assert_allclose(
        ct.auc(scores[None], high)[0], [roc_auc_score(h, scores) for h in high.T]
    )
    _, outcomes, _, _ = synthetic()
    for r in [1, 2]:
        info = outcomes[ct.ICT, r]
        assert info.audit["high_above"]["programmed"] == 0.25
        assert info.high[:, 1].sum() <= len(info.high) // 2


def test_maps_match_direct_fit_and_mask_boundary(tmp_path):
    patterns, outcomes, mask, affine = synthetic()
    count = ct.search(patterns, outcomes, mask, affine, tmp_path)
    assert 0 < count < mask.sum()
    assert len(list(tmp_path.glob("*_folds.nii.gz"))) == 8
    fold = nib.load(tmp_path / "informative_to_affective_shift_pp_r_folds.nii.gz").get_fdata()
    avg = nib.load(tmp_path / "informative_to_affective_shift_pp_r_mean.nii.gz").get_fdata()
    assert np.isnan(fold[0, 0, 0]).all() and np.isfinite(avg).sum() == count
    np.testing.assert_allclose(fold.mean(axis=-1), avg, atol=1e-6)
    assert np.all(avg[np.isfinite(avg)] < -0.999)


def test_summary_counts_participants_not_folds(tmp_path):
    for s in ("a", "b"):
        path = tmp_path / s / "transfer"
        path.mkdir(parents=True)
        (path / "audit.json").write_text("{}")
        data = pd.DataFrame(
            [
                dict(
                    subject=s,
                    roi="dorsal",
                    train_task=ct.ACT,
                    test_task=ct.ICT,
                    train_run=i,
                    test_run=j,
                    train_scan=2 * i - 1,
                    test_scan=2 * j,
                    information="programmed",
                    r=(-1 if s == "a" else 1) * j * 0.25,
                    auc=0.45,
                )
                for i, j in ct.FOLDS
            ]
        )
        data.to_csv(path / "roi_folds.tsv", sep="\t", index=False)
    ct.aggregate(tmp_path, ["a", "b", "c"])
    summary = pd.read_csv(tmp_path / "roi_summary.tsv", sep="\t")
    assert summary.n.iloc[0] == 2 and summary.mean_r.iloc[0] == 0
    data.iloc[:-1].to_csv(path / "roi_folds.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="folds"):
        ct.aggregate(tmp_path, ["a", "b"])


def test_motion_is_separate_from_coverage():
    screen = pd.DataFrame(
        dict(
            subject=["a", "b", "c"],
            all_regions=[True, False, False],
            lower_motion=[True, True, False],
        )
    )
    scores = pd.DataFrame(
        dict(
            subject=["a", "b", "c"],
            roi="posterior",
            train_task=ct.ACT,
            test_task=ct.ICT,
            information="shift_pp",
            r=[0.1, 0.3, -0.4],
            auc=[0.3, 0.6, 0.5],
        )
    )
    summary = sensitivity(scores, screen).set_index("sample")
    assert summary.n.to_dict() == {"available": 3, "all_regions": 1, "lower_motion": 2}
    assert summary.loc["lower_motion", "mean_r"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="Duplicate"):
        sensitivity(pd.concat([scores, scores]), screen)
