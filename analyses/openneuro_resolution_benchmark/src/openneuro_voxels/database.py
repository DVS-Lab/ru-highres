"""SQLite state and audit store for OpenNeuro voxel scans."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openneuro_voxels.acquisition import AcquisitionMetadata
from openneuro_voxels.nifti_header import NiftiHeaderRecord
from openneuro_voxels.s3 import S3Object

SCHEMA_VERSION = 3


class VoxelScanDatabase:
    """Small SQLite wrapper with explicit schema and resumability helpers."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")

    def close(self) -> None:
        self.connection.close()

    def initialize(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS datasets (
                accession TEXT PRIMARY KEY,
                discovered_at TEXT NOT NULL,
                has_bold INTEGER NOT NULL DEFAULT 0,
                object_count INTEGER NOT NULL DEFAULT 0,
                sidecar_manifest TEXT
            );

            CREATE TABLE IF NOT EXISTS discovery_errors (
                accession TEXT PRIMARY KEY,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS s3_objects (
                key TEXT PRIMARY KEY,
                dataset_accession TEXT NOT NULL,
                size INTEGER NOT NULL,
                etag TEXT NOT NULL,
                last_modified TEXT NOT NULL,
                subject TEXT,
                session TEXT,
                task TEXT,
                acquisition TEXT,
                reconstruction TEXT,
                direction TEXT,
                run TEXT,
                echo TEXT,
                part TEXT,
                scan_status TEXT NOT NULL DEFAULT 'discovered',
                compressed_bytes_retrieved INTEGER,
                retry_count INTEGER NOT NULL DEFAULT 0,
                extraction_timestamp TEXT,
                software_version TEXT,
                git_commit TEXT,
                metadata_status TEXT NOT NULL DEFAULT 'not_requested',
                metadata_source_keys TEXT,
                metadata_json TEXT,
                acquisition_type TEXT,
                acquisition_type_confidence TEXT,
                multiband_acceleration_factor REAL,
                slice_acceleration_factor REAL,
                inplane_acceleration_factor REAL,
                repetition_time_s REAL,
                echo_time_s REAL,
                magnetic_field_strength_t REAL,
                manufacturer TEXT,
                pulse_sequence_type TEXT,
                scanning_sequence TEXT,
                sequence_name TEXT,
                protocol_name TEXT,
                FOREIGN KEY(dataset_accession) REFERENCES datasets(accession)
            );

            CREATE TABLE IF NOT EXISTS nifti_headers (
                key TEXT PRIMARY KEY,
                header_type TEXT NOT NULL,
                image_shape TEXT NOT NULL,
                ndim INTEGER NOT NULL,
                n_volumes INTEGER,
                native_voxel_size_x_mm REAL NOT NULL,
                native_voxel_size_y_mm REAL NOT NULL,
                native_voxel_size_z_mm REAL NOT NULL,
                qform_code INTEGER NOT NULL,
                sform_code INTEGER NOT NULL,
                best_affine TEXT NOT NULL,
                orientation_codes TEXT,
                voxel_size_lr_mm REAL,
                voxel_size_ap_mm REAL,
                voxel_size_is_mm REAL,
                axis_mapping_successful INTEGER NOT NULL,
                canonical_voxel_size_lr_mm REAL,
                canonical_voxel_size_ap_mm REAL,
                canonical_voxel_size_is_mm REAL,
                qc_flags TEXT NOT NULL,
                FOREIGN KEY(key) REFERENCES s3_objects(key) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS scan_errors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                dataset_accession TEXT NOT NULL,
                error_class TEXT NOT NULL,
                error_message TEXT NOT NULL,
                compressed_bytes_retrieved INTEGER,
                retry_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(key) REFERENCES s3_objects(key) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS by_dataset ON s3_objects(dataset_accession, key);
            CREATE INDEX IF NOT EXISTS errors_by_key ON scan_errors(key);

            CREATE TABLE IF NOT EXISTS scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                command TEXT NOT NULL,
                software_version TEXT NOT NULL,
                git_commit TEXT,
                parameters TEXT NOT NULL
            );
            """
        )
        self._ensure_columns("datasets", {"sidecar_manifest": "TEXT"})
        self._ensure_columns(
            "s3_objects",
            {
                "metadata_status": "TEXT NOT NULL DEFAULT 'not_requested'",
                "metadata_source_keys": "TEXT",
                "metadata_json": "TEXT",
                "acquisition_type": "TEXT",
                "acquisition_type_confidence": "TEXT",
                "multiband_acceleration_factor": "REAL",
                "slice_acceleration_factor": "REAL",
                "inplane_acceleration_factor": "REAL",
                "repetition_time_s": "REAL",
                "echo_time_s": "REAL",
                "magnetic_field_strength_t": "REAL",
                "manufacturer": "TEXT",
                "pulse_sequence_type": "TEXT",
                "scanning_sequence": "TEXT",
                "sequence_name": "TEXT",
                "protocol_name": "TEXT",
            },
        )
        previous = self.connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if previous and int(previous["value"]) < 3:
            self.connection.execute(
                """UPDATE s3_objects SET metadata_status='not_requested',
                   acquisition_type=NULL, acquisition_type_confidence=NULL"""
            )
        self.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )
        self.connection.commit()

    def _ensure_columns(self, table: str, columns: dict[str, str]) -> None:
        existing = {
            str(row["name"])
            for row in self.connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for name, declaration in columns.items():
            if name not in existing:
                self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    @contextmanager
    def transaction(self) -> Iterator[None]:
        try:
            yield
        except Exception:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def add_dataset(self, accession: str) -> None:
        self.connection.execute(
            """
            INSERT INTO datasets(accession, discovered_at)
            VALUES (?, ?)
            ON CONFLICT(accession) DO NOTHING
            """,
            (accession, utc_now()),
        )

    def upsert_object(self, obj: S3Object) -> None:
        self.add_dataset(obj.dataset)
        # Drop the previous version and its dependent header before changing the ETag.
        self.connection.execute(
            "DELETE FROM s3_objects WHERE key=? AND etag<>?", (obj.key, obj.etag)
        )
        entity_values = obj.entities.as_dict()
        self.connection.execute(
            """
            INSERT INTO s3_objects(
                key, dataset_accession, size, etag, last_modified,
                subject, session, task, acquisition, reconstruction, direction,
                run, echo, part, scan_status
            )
            VALUES (
                :key, :dataset_accession, :size, :etag, :last_modified,
                :subject, :session, :task, :acquisition, :reconstruction, :direction,
                :run, :echo, :part, 'discovered'
            )
            ON CONFLICT(key) DO UPDATE SET
                dataset_accession=excluded.dataset_accession,
                size=excluded.size,
                etag=excluded.etag,
                last_modified=excluded.last_modified,
                subject=excluded.subject,
                session=excluded.session,
                task=excluded.task,
                acquisition=excluded.acquisition,
                reconstruction=excluded.reconstruction,
                direction=excluded.direction,
                run=excluded.run,
                echo=excluded.echo,
                part=excluded.part
            """,
            {
                "key": obj.key,
                "dataset_accession": obj.dataset,
                "size": obj.size,
                "etag": obj.etag,
                "last_modified": obj.last_modified,
                **entity_values,
            },
        )

    def replace_manifest(
        self, accession: str, objects: Iterator[S3Object], sidecars: dict[str, str]
    ) -> int:
        """Replace only after a complete listing. Caller owns the transaction."""
        self.add_dataset(accession)
        self.connection.execute("CREATE TEMP TABLE IF NOT EXISTS seen(key TEXT PRIMARY KEY)")
        self.connection.execute("DELETE FROM seen")
        count = 0
        for obj in objects:
            self.upsert_object(obj)
            self.connection.execute("INSERT INTO seen VALUES (?)", (obj.key,))
            count += 1
        self.connection.execute(
            """DELETE FROM s3_objects WHERE dataset_accession=?
               AND key NOT IN (SELECT key FROM seen)""",
            (accession,),
        )
        manifest = json.dumps(sidecars, sort_keys=True)
        self.connection.execute(
            """UPDATE s3_objects SET metadata_status='not_requested',
                   acquisition_type=NULL, acquisition_type_confidence=NULL
               WHERE dataset_accession=? AND
                   (SELECT sidecar_manifest FROM datasets WHERE accession=?) IS NOT ?""",
            (accession, accession, manifest),
        )
        self.connection.execute(
            """
            UPDATE datasets
            SET has_bold = ?, object_count = ?, sidecar_manifest = ?, discovered_at = ?
            WHERE accession = ?
            """,
            (int(count > 0), count, manifest, utc_now(), accession),
        )
        self.connection.execute("DELETE FROM discovery_errors WHERE accession=?", (accession,))
        return count

    def sidecar_manifest(self, accession: str) -> dict[str, str]:
        row = self.connection.execute(
            "SELECT sidecar_manifest FROM datasets WHERE accession=?", (accession,)
        ).fetchone()
        if row["sidecar_manifest"] is None:
            raise ValueError("Run discover again to index BIDS JSON files before scanning.")
        return dict(json.loads(row["sidecar_manifest"]))

    def should_skip_success(self, key: str, etag: str, *, force: bool = False) -> bool:
        if force:
            return False
        row = self.connection.execute(
            """
            SELECT scan_status, etag, metadata_status
            FROM s3_objects
            WHERE key = ?
            """,
            (key,),
        ).fetchone()
        return bool(
            row
            and row["scan_status"] == "success"
            and row["etag"] == etag
            and row["metadata_status"] not in ("not_requested", "error")
        )

    def objects_to_scan(
        self, *, dataset: str, after: str, limit: int, force: bool = False
    ) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """
                SELECT o.key, o.etag, o.scan_status, h.image_shape
                FROM s3_objects o LEFT JOIN nifti_headers h ON o.key=h.key
                WHERE o.dataset_accession=? AND o.key>? AND
                    (? OR o.scan_status!='success'
                       OR o.metadata_status IN ('not_requested','error'))
                ORDER BY o.key LIMIT ?
                """,
                (dataset, after, force, limit),
            )
        )

    def record_header(
        self,
        *,
        key: str,
        record: NiftiHeaderRecord,
        compressed_bytes_retrieved: int,
        retry_count: int,
        software_version: str,
        git_commit: str | None,
    ) -> None:
        payload = asdict(record)
        self.connection.execute(
            """
            INSERT INTO nifti_headers(
                key, header_type, image_shape, ndim, n_volumes,
                native_voxel_size_x_mm, native_voxel_size_y_mm, native_voxel_size_z_mm,
                qform_code, sform_code, best_affine, orientation_codes,
                voxel_size_lr_mm, voxel_size_ap_mm, voxel_size_is_mm,
                axis_mapping_successful,
                canonical_voxel_size_lr_mm, canonical_voxel_size_ap_mm,
                canonical_voxel_size_is_mm, qc_flags
            )
            VALUES (
                :key, :header_type, :image_shape, :ndim, :n_volumes,
                :native_voxel_size_x_mm, :native_voxel_size_y_mm, :native_voxel_size_z_mm,
                :qform_code, :sform_code, :best_affine, :orientation_codes,
                :voxel_size_lr_mm, :voxel_size_ap_mm, :voxel_size_is_mm,
                :axis_mapping_successful,
                :canonical_voxel_size_lr_mm, :canonical_voxel_size_ap_mm,
                :canonical_voxel_size_is_mm, :qc_flags
            )
            ON CONFLICT(key) DO UPDATE SET
                header_type=excluded.header_type,
                image_shape=excluded.image_shape,
                ndim=excluded.ndim,
                n_volumes=excluded.n_volumes,
                native_voxel_size_x_mm=excluded.native_voxel_size_x_mm,
                native_voxel_size_y_mm=excluded.native_voxel_size_y_mm,
                native_voxel_size_z_mm=excluded.native_voxel_size_z_mm,
                qform_code=excluded.qform_code,
                sform_code=excluded.sform_code,
                best_affine=excluded.best_affine,
                orientation_codes=excluded.orientation_codes,
                voxel_size_lr_mm=excluded.voxel_size_lr_mm,
                voxel_size_ap_mm=excluded.voxel_size_ap_mm,
                voxel_size_is_mm=excluded.voxel_size_is_mm,
                axis_mapping_successful=excluded.axis_mapping_successful,
                canonical_voxel_size_lr_mm=excluded.canonical_voxel_size_lr_mm,
                canonical_voxel_size_ap_mm=excluded.canonical_voxel_size_ap_mm,
                canonical_voxel_size_is_mm=excluded.canonical_voxel_size_is_mm,
                qc_flags=excluded.qc_flags
            """,
            {
                **payload,
                "key": key,
                "image_shape": json.dumps(payload["image_shape"]),
                "best_affine": json.dumps(payload["best_affine"]),
                "orientation_codes": json.dumps(payload["orientation_codes"])
                if payload["orientation_codes"] is not None
                else None,
                "axis_mapping_successful": int(payload["axis_mapping_successful"]),
                "qc_flags": json.dumps(payload["qc_flags"]),
            },
        )
        self.connection.execute(
            """
            UPDATE s3_objects
            SET scan_status='success',
                compressed_bytes_retrieved=?,
                retry_count=?,
                extraction_timestamp=?,
                software_version=?,
                git_commit=?
            WHERE key=?
            """,
            (
                compressed_bytes_retrieved,
                retry_count,
                utc_now(),
                software_version,
                git_commit,
                key,
            ),
        )

    def record_acquisition_metadata(self, *, key: str, metadata: AcquisitionMetadata) -> None:
        values = metadata.as_database_values()
        self.connection.execute(
            """
            UPDATE s3_objects
            SET metadata_status=:metadata_status,
                metadata_source_keys=:metadata_source_keys,
                metadata_json=:metadata_json,
                acquisition_type=:acquisition_type,
                acquisition_type_confidence=:acquisition_type_confidence,
                multiband_acceleration_factor=:multiband_acceleration_factor,
                slice_acceleration_factor=:slice_acceleration_factor,
                inplane_acceleration_factor=:inplane_acceleration_factor,
                repetition_time_s=:repetition_time_s,
                echo_time_s=:echo_time_s,
                magnetic_field_strength_t=:magnetic_field_strength_t,
                manufacturer=:manufacturer,
                pulse_sequence_type=:pulse_sequence_type,
                scanning_sequence=:scanning_sequence,
                sequence_name=:sequence_name,
                protocol_name=:protocol_name
            WHERE key=:key
            """,
            {**values, "key": key},
        )

    def record_error(
        self,
        *,
        key: str,
        dataset_accession: str,
        error_class: str,
        error_message: str,
        compressed_bytes_retrieved: int,
        retry_count: int,
    ) -> None:
        self.connection.execute("DELETE FROM nifti_headers WHERE key=?", (key,))
        self.connection.execute(
            """
            INSERT INTO scan_errors(
                key, dataset_accession, error_class, error_message,
                compressed_bytes_retrieved, retry_count, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                dataset_accession,
                error_class,
                error_message[:2000],
                compressed_bytes_retrieved,
                retry_count,
                utc_now(),
            ),
        )
        self.connection.execute(
            """
            UPDATE s3_objects
            SET scan_status='failed',
                compressed_bytes_retrieved=?,
                retry_count=?,
                extraction_timestamp=?
            WHERE key=?
            """,
            (compressed_bytes_retrieved, retry_count, utc_now(), key),
        )

    def begin_scan_run(
        self,
        *,
        command: str,
        software_version: str,
        git_commit: str | None,
        parameters: dict[str, Any],
    ) -> int:
        cursor = self.connection.execute(
            """
            INSERT INTO scan_runs(started_at, command, software_version, git_commit, parameters)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                utc_now(),
                command,
                software_version,
                git_commit,
                json.dumps(parameters, sort_keys=True),
            ),
        )
        self.connection.commit()
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return a scan run id")
        return int(cursor.lastrowid)

    def finish_scan_run(self, run_id: int) -> None:
        self.connection.execute(
            "UPDATE scan_runs SET finished_at = ? WHERE id = ?",
            (utc_now(), run_id),
        )
        self.connection.commit()


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()
