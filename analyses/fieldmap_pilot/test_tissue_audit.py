"""Synthetic checks of disjoint mask changes and T1w tissue attribution."""

import nibabel as nib
import numpy as np
import pytest

from tissue_audit import LABELS, changes, counts, load_anatomy


def test_changes_are_not_net_growth():
    original = np.array([True, True, False, False, False])
    padded = np.array([True, False, True, True, False])
    masks = changes(original, padded)
    assert np.flatnonzero(masks["added"]).tolist() == [2, 3]
    assert np.flatnonzero(masks["removed"]).tolist() == [1]
    assert np.flatnonzero(masks["retained"]).tolist() == [0]


def test_tissue_partition_separates_csf_background_and_unlabelled():
    inside = np.array([True, True, True, False, True, True])
    selection = np.array([True, True, True, True, True, False])
    stats = counts(
        selection, inside, np.array([1, 2, 3, 1, 0, 2]), np.array([0.8, 0.9, 0.1, 1, 0, 1])
    )
    assert stats == {
        "GM": 1,
        "WM": 1,
        "CSF": 1,
        "outside": 1,
        "unclassified": 1,
        "total": 5,
        "GM_WM": 2,
        "weighted_GM_WM": pytest.approx(1.8),
    }


def test_verify_tissue_dictionary_against_probability_maps(tmp_path):
    p = tmp_path / "synthetic"
    (p / "anat").mkdir(parents=True)
    prefix = p / "anat" / p.name
    labels = np.arange(8, dtype=np.uint8).reshape(2, 2, 2) % 4

    def save(suffix, array):
        nib.save(nib.Nifti1Image(array.astype(np.uint8), np.eye(4)), f"{prefix}_{suffix}.nii.gz")

    save("desc-brain_mask", labels > 0)
    save("dseg", labels)
    for name, label in LABELS.items():
        save(f"label-{name}_probseg", labels == label)
    load_anatomy(p)
    save("label-GM_probseg", labels == LABELS["WM"])
    with pytest.raises(ValueError, match="label for GM"):
        load_anatomy(p)
