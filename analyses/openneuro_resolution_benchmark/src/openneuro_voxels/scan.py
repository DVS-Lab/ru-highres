"""Discovery and partial-header scan orchestration."""

from __future__ import annotations

import json
import logging
import random
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError

from openneuro_voxels import __version__
from openneuro_voxels.acquisition import AcquisitionMetadata
from openneuro_voxels.config import ScanConfig
from openneuro_voxels.database import VoxelScanDatabase, utc_now
from openneuro_voxels.nifti_header import (
    HeaderParseError,
    InsufficientHeaderBytes,
    NiftiHeaderRecord,
    parse_header_from_object_bytes,
)
from openneuro_voxels.s3 import (
    anonymous_openneuro_client,
    get_range,
    list_bold_objects,
    list_dataset_prefixes,
)
from openneuro_voxels.sidecars import SidecarIndex

DEFAULT_RANGE_STEPS = (8 * 1024, 32 * 1024, 128 * 1024, 512 * 1024, 2 * 1024 * 1024)


@dataclass(frozen=True)
class ScanObjectResult:
    key: str
    dataset: str
    ok: bool
    compressed_bytes_retrieved: int
    retry_count: int
    error_class: str | None = None
    error_message: str | None = None
    header: NiftiHeaderRecord | None = None
    metadata: AcquisitionMetadata | None = None


class RateLimiter:
    """Thread-safe fixed-window-ish limiter for polite S3 access."""

    def __init__(self, requests_per_second: float | None) -> None:
        self.interval = 1.0 / requests_per_second if requests_per_second else 0.0
        self._lock = Lock()
        self._next_time = 0.0

    def wait(self) -> None:
        if self.interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_time:
                time.sleep(self._next_time - now)
                now = time.monotonic()
            self._next_time = now + self.interval


def discover(
    *,
    database_path: Path,
    client: BaseClient,
    bucket: str,
    datasets: list[str] | None = None,
    max_datasets: int | None = None,
) -> dict[str, int]:
    """Populate the object manifest in SQLite."""

    db = VoxelScanDatabase(database_path)
    db.initialize()
    try:
        accessions = datasets if datasets else list(list_dataset_prefixes(client, bucket=bucket))
        if max_datasets is not None:
            accessions = accessions[:max_datasets]

        total_objects = failures = 0
        for accession in accessions:
            sidecars: dict[str, str] = {}
            objects = list_bold_objects(client, accession, bucket=bucket, sidecars=sidecars)
            try:
                with db.transaction():
                    total_objects += db.replace_manifest(accession, objects, sidecars)
            except (BotoCoreError, ClientError, OSError) as exc:
                logging.warning("Discovery failed for %s: %s", accession, exc)
                failures += 1
                with db.transaction():
                    db.connection.execute(
                        "INSERT OR REPLACE INTO discovery_errors VALUES (?, ?, ?)",
                        (accession, str(exc)[:2000], utc_now()),
                    )
        return {
            "datasets_examined": len(accessions),
            "discovery_failures": failures,
            "bold_objects": total_objects,
        }
    finally:
        db.close()


def scan_database(
    *,
    config: ScanConfig,
    client: BaseClient | None = None,
    datasets: list[str] | None = None,
) -> dict[str, int]:
    """Scan discovered objects in the database using bounded concurrency."""

    db = VoxelScanDatabase(config.database)
    db.initialize()
    commit = get_git_commit()
    run_id = db.begin_scan_run(
        command="scan",
        software_version=__version__,
        git_commit=commit,
        parameters={
            "workers": config.workers,
            "requests_per_second": config.requests_per_second,
            "max_range_bytes": config.max_range_bytes,
            "retries": config.retries,
            "timeout": config.timeout,
            "fallback": config.fallback,
            "datasets": datasets,
            "force": config.force,
            "resume": config.resume,
        },
    )
    s3_client = client or anonymous_openneuro_client(
        region_name=config.region, timeout=config.timeout
    )
    limiter = RateLimiter(config.requests_per_second)
    force = config.force or not config.resume
    successes = failures = 0
    try:
        active = db.connection.execute(
            """SELECT accession FROM datasets WHERE has_bold=1 AND
               accession NOT IN (SELECT accession FROM discovery_errors) ORDER BY accession"""
        ).fetchall()
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            for dataset_row in active:
                accession = dataset_row["accession"]
                if datasets is not None and accession not in datasets:
                    continue
                index = SidecarIndex(
                    db.sidecar_manifest(accession), s3_client, config.bucket, limiter.wait
                )
                after = ""
                # Bound both SQLite reads and outstanding requests. One writer commits
                # each result so interruption cannot leave a half-written header.
                while batch := db.objects_to_scan(
                    dataset=accession, after=after, limit=config.workers * 4, force=force
                ):
                    futures = [
                        executor.submit(
                            scan_one_object,
                            client=s3_client,
                            dataset=accession,
                            row=row,
                            config=config,
                            limiter=limiter,
                            sidecars=index,
                        )
                        for row in batch
                    ]
                    for future in as_completed(futures):
                        result = future.result()
                        with db.transaction():
                            if result.metadata is not None:
                                db.record_acquisition_metadata(
                                    key=result.key, metadata=result.metadata
                                )
                            if result.header is not None:
                                db.record_header(
                                    key=result.key,
                                    record=result.header,
                                    compressed_bytes_retrieved=result.compressed_bytes_retrieved,
                                    retry_count=result.retry_count,
                                    software_version=__version__,
                                    git_commit=commit,
                                )
                            if not result.ok:
                                db.record_error(
                                    key=result.key,
                                    dataset_accession=accession,
                                    error_class=result.error_class or "UnknownError",
                                    error_message=result.error_message or "",
                                    compressed_bytes_retrieved=result.compressed_bytes_retrieved,
                                    retry_count=result.retry_count,
                                )
                        successes += int(result.ok)
                        failures += int(not result.ok)
                    after = batch[-1]["key"]
        db.finish_scan_run(run_id)
    finally:
        db.close()
    return {"requested": successes + failures, "successes": successes, "failures": failures}


def scan_one_object(
    *,
    client: BaseClient,
    dataset: str,
    row: sqlite3.Row,
    config: ScanConfig,
    limiter: RateLimiter,
    sidecars: SidecarIndex,
) -> ScanObjectResult:
    """Read one header, or just refresh metadata for a known-good header."""
    key = row["key"]
    cached = row["scan_status"] == "success" and row["image_shape"]
    if config.resume and not config.force and cached:
        metadata = sidecars.load(key, tuple(json.loads(row["image_shape"])))
        return ScanObjectResult(key, dataset, True, 0, 0, metadata=metadata)

    compressed = key.endswith(".nii.gz")
    limit = config.max_range_bytes if compressed else min(540, config.max_range_bytes)
    steps = [step for step in DEFAULT_RANGE_STEPS if step < limit] + [limit]
    received = retries = 0
    for size in steps:
        for attempt in range(config.retries + 1):
            try:
                limiter.wait()
                payload = get_range(
                    client, bucket=config.bucket, key=key, range_bytes=size, etag=row["etag"]
                )
                received += len(payload)
                record = parse_header_from_object_bytes(payload, is_gzipped=compressed)
            except InsufficientHeaderBytes as exc:
                if size < limit:
                    break
                return ScanObjectResult(
                    key, dataset, False, received, retries, type(exc).__name__, str(exc)
                )
            except (BotoCoreError, ClientError, OSError, HeaderParseError) as exc:
                permanent = isinstance(exc, HeaderParseError) or (
                    isinstance(exc, ClientError)
                    and exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                    in (400, 403, 404, 412, 416)
                )
                if permanent or attempt == config.retries:
                    return ScanObjectResult(
                        key, dataset, False, received, retries, type(exc).__name__, str(exc)
                    )
                retries += 1
                _sleep_for_retry(attempt)
                continue
            return ScanObjectResult(
                key, dataset, True, received, retries, header=record,
                metadata=sidecars.load(key, record.image_shape),
            )
    raise ValueError("Invalid range or retry configuration")


def discover_and_scan(
    *,
    config: ScanConfig,
    datasets: list[str] | None = None,
    max_datasets: int | None = None,
) -> dict[str, int]:
    client = anonymous_openneuro_client(region_name=config.region, timeout=config.timeout)
    if max_datasets is not None:
        available = datasets or list(list_dataset_prefixes(client, bucket=config.bucket))
        datasets = available[:max_datasets]
        if not datasets:
            raise ValueError("No datasets selected")
    discovery = discover(
        database_path=config.database,
        client=client,
        bucket=config.bucket,
        datasets=datasets,
        max_datasets=max_datasets,
    )
    scanned = scan_database(config=config, client=client, datasets=datasets)
    return {**discovery, **scanned}


def get_git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    commit = result.stdout.strip()
    return f"{commit}-dirty" if status.stdout.strip() else commit


def _sleep_for_retry(attempt: int) -> None:
    base = min(2**attempt, 30)
    time.sleep(base + random.uniform(0, 0.25 * base))
