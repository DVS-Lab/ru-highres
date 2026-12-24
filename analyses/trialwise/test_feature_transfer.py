"""Synthetic coverage, train/test separation, and paired scoring checks."""

import numpy as np
import pandas as pd
import pytest

from feature_inputs import atlas_labels
from feature_transfer import (
    BASE,
    METHODS,
    components,
    destinations,
    features,
    parcel_means,
    participant_scores,
    pooled_features,
    stable,
    standardize,
    summary,
)


def test_parcels_prioritize_nuclei_exclude_background_and_small_labels():
    labels = atlas_labels(
        np.array([1, 1, 0, 4, 0]),
        np.array([2, 13, 12, 11, 21]),
        np.array([False, True, False, False, True]),
    )
    np.testing.assert_array_equal(labels, [1, 49, 0, 107, 117])
    ids = np.repeat(labels, [30, 29, 31, 40, 32])
    means = parcel_means(np.stack([ids, ids + 1]), ids)
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(means[0])), [1, 107, 117])
    np.testing.assert_allclose(means[:, 107], [107, 108])


def test_pca_projection_and_training_only_selection():
    rng = np.random.default_rng(16)
    train = rng.normal(size=(27, 300))
    test = rng.normal(size=(8, 300))
    y = rng.normal(size=(len(train), 2))
    a, b = components(train, test)
    x, z = standardize(train, test)
    np.testing.assert_allclose(a @ a.T, x @ x.T, atol=1e-9)
    np.testing.assert_allclose(b @ a.T, z @ x.T, atol=1e-9)
    base = list(features(train, test, y))
    perturbed = list(features(train, np.vstack([test, 100 * test]), y))
    for (name, pred, counts), (other, pred2, counts2) in zip(
        base, perturbed, strict=True
    ):
        assert name == other and counts == counts2 and pred.shape == (8, 2)
        np.testing.assert_allclose(pred, pred2[:8], atol=1e-9)
    assert {a[0] for a in base} == {"pca10", "lasso_pcr", "reliable"}


def test_voxel_selection_rejects_sign_reversal():
    rng = np.random.default_rng(42)
    y = rng.normal(size=40)
    train = rng.normal(size=(len(y), 100))
    train[:, 1] = -y
    train[:, 2] = y
    train[20:, 2] *= -1
    np.testing.assert_array_equal(stable(train, y), [1])


def test_held_person_cannot_select_parcels_or_affect_training_imputation():
    people = {}
    for i in range(5):
        data = np.array([[i, np.nan if i == 4 else 1.0, np.nan if i < 2 else 2.0]])
        people[i] = (
            {"source": {"parcels": data}},
            {"source": (np.array([[float(i)]]), None)},
        )
    # Held person has no source scores, and a value only in an unsupported parcel.
    people[5] = ({"test": {"parcels": np.array([[99.0, np.nan, 100.0]])}}, {})
    train, test, y = pooled_features(people, 5, "source", ["test"], "parcels")
    np.testing.assert_array_equal(train[:, 0], np.arange(5))
    np.testing.assert_array_equal(y[:, 0], np.arange(5))
    np.testing.assert_array_equal(train[:, 1], 1.0)
    np.testing.assert_array_equal(test, [[99.0, 1.0]])


def test_run_pairing_and_missing_participant_guard():
    keys = [(t, i) for t in ("affective", "informative", "card") for i in [1, 2]]
    assert destinations(keys[:4], keys[0], False) == keys[2:4]
    assert destinations(keys, keys[-1], True) == keys[:-1]
    folds = [
        dict(
            source=k,
            method=BASE,
            points=0.25,
            programmed=0.2,
            shift_pp=-0.1,
            held_out_auc=0.5,
        )
        for k in keys[-2:]
    ]
    result = participant_scores(folds, True)
    assert result.points_minus_shift.iloc[0] == pytest.approx(0.35)
    with pytest.raises(ValueError, match="Duplicate"):
        participant_scores([folds[0]] * 2, True)
    frame = pd.concat(
        [
            result.assign(subject=s, method=m, analysis="guess")
            for s in ("a", "b")
            for m in METHODS
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="Unpaired"):
        summary(frame.iloc[1:], {"guess": {"a", "b"}})


def test_changes_are_paired_before_group_summaries():
    rows = []
    for person, value in enumerate([0.5, -0.4, 0.1]):
        for i, method in enumerate(METHODS):
            offset = 0.01 * i * (person + 1)
            rows.append(
                dict(
                    analysis="main",
                    method=method,
                    subject=person,
                    programmed=value + offset,
                    shift_pp=-value,
                    programmed_minus_shift=2 * value + offset,
                )
            )
    table = summary(pd.DataFrame(rows[::-1]), {"main": set(range(3))})
    change = table.query(
        "method=='parcels' and metric=='programmed_minus_shift' and estimate=='paired_change'"
    ).iloc[0]
    assert change["mean"] == pytest.approx(0.02) and change.above == 3
    assert change["high"] < 0.05
