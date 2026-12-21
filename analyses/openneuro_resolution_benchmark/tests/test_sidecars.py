from __future__ import annotations

from io import BytesIO
from unittest.mock import Mock

import pytest

from openneuro_voxels.acquisition import classify_acquisition_metadata
from openneuro_voxels.sidecars import SidecarIndex


def test_inherit_echo_metadata_and_cache_across_runs() -> None:
    key = (
        "ds000001/sub-01/ses-mri/func/"
        "sub-01_ses-mri_task-rest_acq-highres_run-1_echo-1_bold.nii.gz"
    )
    root = "ds000001/task-rest_echo-1_bold.json"
    override = key.replace(".nii.gz", ".json")
    manifest = {root: "abc", root.replace("echo-1", "echo-2"): "def", override: "ghi"}
    client = Mock()
    client.get_object.side_effect = [
        {"Body": BytesIO(b'{"MultibandAccelerationFactor": 1, "RepetitionTime": 2}')},
        {"Body": BytesIO(b'{"MultibandAccelerationFactor": 4}')},
    ]
    index = SidecarIndex(manifest, client, "bucket", lambda: None)
    first = index.load(key, (32, 32, 16))
    second = index.load(key.replace("run-1", "run-2"), (32, 32, 16))
    assert first.metadata_source_keys == (root, override)
    assert first.acquisition_type == "multiband_or_sms"
    assert first.repetition_time_s == 2
    assert second.acquisition_type == "single_band"
    assert client.get_object.call_count == 2


def test_same_level_conflict_is_unknown() -> None:
    index = SidecarIndex(
        {"ds1/bold.json": "a", "ds1/task-rest_bold.json": "b"}, Mock(), "b", lambda: None
    )
    result = index.load("ds1/sub-1/func/sub-1_task-rest_bold.nii", (32, 32, 16))
    assert result.metadata_status == "ambiguous"
    assert result.acquisition_type == "unknown"


def test_multiband_factor_classifies_as_multiband() -> None:
    metadata = classify_acquisition_metadata({"MultibandAccelerationFactor": 4})

    assert metadata.acquisition_type == "multiband_or_sms"
    assert metadata.acquisition_type_confidence == "explicit_factor"


def test_sequence_text_classifies_as_multiband() -> None:
    metadata = classify_acquisition_metadata({"ProtocolName": "task_mb4_sms"})

    assert metadata.acquisition_type == "multiband_or_sms"
    assert metadata.acquisition_type_confidence == "sequence_text"


def test_sparse_or_grappa_metadata_is_not_single_band_evidence() -> None:
    metadata = classify_acquisition_metadata(
        {
            "RepetitionTime": 2.0,
            "ParallelReductionFactorInPlane": 2,
            "SequenceName": "epfid2d1_128",
        }
    )

    assert metadata.acquisition_type == "unknown"
    assert metadata.inplane_acceleration_factor == 2


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"MultibandAccelerationFactor": 1}, "single_band"),
        ({"SliceTiming": [0, 1, 0.5, 1.5]}, "single_band"),
        ({"SliceTiming": [0, 1, 0, 1]}, "multiband_or_sms"),
        ({"SliceTiming": [0, 1, 0, 1], "MultibandAccelerationFactor": 1}, "unknown"),
        ({"SliceTiming": [0, 1, 0, 1.5]}, "unknown"),
        ({"SliceTiming": [0, 1, 2]}, "unknown"),
        ({"SliceTiming": [0, 1, 2, 3], "SliceEncodingDirection": "i"}, "unknown"),
        ({"SliceTiming": [0, 1, 2, 3], "MRAcquisitionType": "3D"}, "unknown"),
        ({"SliceTiming": [0, 1, 2, 3], "RepetitionTime": 2}, "unknown"),
        ({"SliceAccelerationFactor": 2, "MultibandAccelerationFactor": 1}, "unknown"),
        ({"MultibandAccelerationFactor": 0}, "unknown"),
        ({"ProtocolName": "task_mb1"}, "unknown"),
        ({"RepetitionTime": 2, "TaskName": "mixed-gambles task"}, "unknown"),
    ],
)
def test_band_evidence(fields, expected) -> None:
    result = classify_acquisition_metadata(fields, image_shape=(32, 32, 4, 10))
    assert result.acquisition_type == expected


def test_missing_metadata_is_unknown() -> None:
    metadata = classify_acquisition_metadata({}, metadata_status="missing")

    assert metadata.acquisition_type == "unknown"
    assert metadata.acquisition_type_confidence == "metadata_missing"
