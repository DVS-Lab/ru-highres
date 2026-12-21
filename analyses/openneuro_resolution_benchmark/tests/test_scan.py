from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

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
        {"Contents": contents[:1]}, {"Contents": contents[1:]}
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
