from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from openneuro_voxels.acquisition import compare_task_spacing
from openneuro_voxels.config import ScanConfig
from openneuro_voxels.s3 import get_range
from openneuro_voxels.scan import discover, scan_database

IMAGE = "ds1/sub-1/func/sub-1_task-a_run-1_bold.nii"
JSON = "ds1/task-a_bold.json"


def listing(client, database, manifest):
    contents = [
        {"Key": key, "Size": 999, "ETag": etag, "LastModified": datetime.now(UTC)}
        for key, etag in manifest.items()
    ]
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": contents[:1]},
        {"Contents": contents[1:]},
    ]
    return discover(database_path=database, client=client, bucket="test", datasets=["ds1"])


def response(payload):
    return {"Body": BytesIO(payload), "ResponseMetadata": {"HTTPStatusCode": 206}}


def test_rediscovery_updates_only_changed_objects(tmp_path, nifti1_header_factory):
    config = ScanConfig(database=tmp_path / "pilot.sqlite")
    client = Mock()
    listing(client, config.database, {IMAGE: '"v1"', JSON: '"j1"'})
    client.get_object.side_effect = [
        response(nifti1_header_factory()),
        response(b'{"MultibandAccelerationFactor": 1}'),
        response(b'{"MultibandAccelerationFactor": 3}'),
        response(nifti1_header_factory()),
        response(b'{"MultibandAccelerationFactor": 3}'),
    ]
    assert scan_database(config=config, client=client)["successes"] == 1
    assert client.get_object.call_args_list[0].kwargs["Range"] == "bytes=0-539"
    assert scan_database(config=config, client=client)["requested"] == 0
    listing(client, config.database, {IMAGE: '"v1"', JSON: '"j2"'})
    assert scan_database(config=config, client=client)["successes"] == 1
    assert client.get_object.call_count == 3
    assert client.get_object.call_args.kwargs["Key"] == JSON
    with sqlite3.connect(config.database) as db:
        assert db.execute("SELECT acquisition_type FROM s3_objects").fetchone()[0] == (
            "multiband_or_sms"
        )
        listing(client, config.database, {IMAGE: '"v2"', JSON: '"j2"'})
        assert not db.execute("SELECT key FROM nifti_headers").fetchall()
        assert scan_database(config=config, client=client)["successes"] == 1
        assert client.get_object.call_args_list[3].kwargs["IfMatch"] == '"v2"'
        listing(client, config.database, {})
        assert not db.execute("SELECT key FROM nifti_headers").fetchall()


def test_interrupted_scan_resumes_without_duplicates(tmp_path, nifti1_header_factory):
    client = Mock()
    config = ScanConfig(database=tmp_path / "scan.sqlite", workers=1)
    manifest = {IMAGE.replace("run-1", f"run-{i}"): '"v1"' for i in range(5)}
    listing(client, config.database, manifest)
    header = nifti1_header_factory()
    client.get_object.side_effect = [response(header) for _ in range(4)] + [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        scan_database(config=config, client=client)
    client.get_object.side_effect = [response(header)]
    assert scan_database(config=config, client=client)["requested"] == 1
    assert scan_database(config=config, client=client)["requested"] == 0
    with sqlite3.connect(config.database) as db:
        assert db.execute("SELECT count(*) FROM nifti_headers").fetchone()[0] == 5
        assert db.execute("SELECT COUNT(*) FROM scan_runs WHERE finished_at IS NULL").fetchone()[0]


def test_permanent_errors_do_not_expand_ranges(tmp_path):
    client = Mock()
    config = ScanConfig(database=tmp_path / "scan.sqlite")
    listing(client, config.database, {IMAGE + ".gz": '"v1"'})
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
        "GetObject",
    )
    assert scan_database(config=config, client=client)["failures"] == 1
    assert client.get_object.call_count == 1


def test_never_read_non_range_response():
    client = Mock()
    body = Mock()
    client.get_object.return_value = {"Body": body, "ResponseMetadata": {"HTTPStatusCode": 200}}
    with pytest.raises(OSError):
        get_range(client, bucket="test", key=IMAGE, range_bytes=540)
    body.read.assert_not_called()
    body.close.assert_called_once()


def test_task_ranking_reclassifies_legacy_metadata_and_counts_each_triplet_once():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE s3_objects(
                key, dataset_accession, task, metadata_status, metadata_json, scan_status
            );
            CREATE TABLE nifti_headers(
                key, image_shape, native_voxel_size_x_mm, native_voxel_size_y_mm,
                native_voxel_size_z_mm, canonical_voxel_size_lr_mm,
                canonical_voxel_size_ap_mm, canonical_voxel_size_is_mm,
                qc_flags, axis_mapping_successful, qform_code, sform_code
            );
        """)

        def add(key, ds, mm, task="task", status="success", **meta):
            data = {"SliceTiming": [0, 0.5, 1], "MagneticFieldStrength": 3, **meta}
            db.execute(
                "INSERT INTO s3_objects VALUES (?,?,?,'found',?,?)",
                (key, ds, task, json.dumps(data), status),
            )
            if status == "success":
                # Slice axis is i, so a 4-mm first axis is not an in-plane measurement.
                db.execute(
                    """INSERT INTO nifti_headers VALUES
                       (?, '[3, 32, 32, 100]', 4, 1, ?, 4, 1, ?, '[]', 1, 1, 1)""",
                    (key, mm, mm),
                )

        add(1, "ds1", 1.5)
        add(2, "ds1", 1.5)
        add(3, "ds1", 2.0)
        add(4, "ds2", 1.758, MultibandAccelerationFactor=1)
        add(5, "ds3", 1.2, task="RestEyesClosed")
        add(6, "ds4", 1.4)
        add(7, "ds4", 2.4, status="failed")
        add(8, "ds5", 1.2, SliceTiming=[])
        add(9, "ds6", 1.2)
        add(
            10,
            "ds6",
            1.2,
            SliceTiming=[],
            MultibandAccelerationFactor=2,
            SliceEncodingDirection="i",
        )
        rows = {(r["comparison_group"], r["unit"]): r for r in compare_task_spacing(db)}
        all_rows = rows["single_band", "dataset_resolution"]
        assert all_rows["n"] == 3
        assert all_rows["n_finer"] == all_rows["n_tied"] == all_rows["n_coarser"] == 1
        assert all_rows["reference_insertion_rank"] == 2
        assert rows["single_band_3T", "dataset_finest_eligible"]["n"] == 2
        assert rows["single_band_explicit", "dataset_resolution"]["n"] == 1
        assert rows["multiband_or_sms", "dataset_resolution"]["n"] == 0
        assert rows["multiband_or_sms", "dataset_resolution"]["reference_insertion_rank"] is None
