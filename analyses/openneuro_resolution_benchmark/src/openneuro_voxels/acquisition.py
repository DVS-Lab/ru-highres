"""Evidence rules for BOLD slice acceleration and in-plane spacing."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

_MULTIBAND_TEXT_RE = re.compile(
    r"(?<![a-z0-9])(?:multi[-_ ]?band|sms|mb)(?:[-_ ]?(\d+))?(?![a-z0-9])", re.I
)


@dataclass(frozen=True)
class AcquisitionMetadata:
    metadata_status: str
    metadata_source_keys: tuple[str, ...]
    metadata_json: dict[str, Any]
    acquisition_type: str
    acquisition_type_confidence: str
    multiband_acceleration_factor: float | None
    slice_acceleration_factor: float | None
    inplane_acceleration_factor: float | None
    repetition_time_s: float | None
    echo_time_s: float | None
    magnetic_field_strength_t: float | None
    manufacturer: str | None
    pulse_sequence_type: str | None
    scanning_sequence: str | None
    sequence_name: str | None
    protocol_name: str | None

    def as_database_values(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["metadata_source_keys"] = json.dumps(payload["metadata_source_keys"])
        payload["metadata_json"] = json.dumps(payload["metadata_json"], sort_keys=True)
        return payload


def slice_axis(metadata: dict[str, Any], shape: tuple[int, ...]) -> int | None:
    """Find the slice dimension from its direction or a unique timing-length match."""
    if len(shape) < 3:
        return None
    direction = metadata.get("SliceEncodingDirection")
    if direction in ("i", "i-", "j", "j-", "k", "k-"):
        return "ijk".index(direction[0])
    times = metadata.get("SliceTiming")
    if direction is None and isinstance(times, list) and shape[:3].count(len(times)) == 1:
        return shape[:3].index(len(times))
    return None


def _timing_factor(metadata: dict[str, Any], shape: tuple[int, ...]) -> int | None:
    """Use only complete timing vectors with a consistent simultaneous slice count."""
    times = metadata.get("SliceTiming")
    axis = slice_axis(metadata, shape)
    if not isinstance(times, list) or len(times) < 2 or axis is None or shape[axis] != len(times):
        return None
    tr = _as_float(metadata.get("RepetitionTime"))
    values = [_as_float(value) for value in times]
    if any(v is None or v < 0 or (tr is not None and v >= tr) for v in values):
        return None
    counts = Counter(values)
    if len(counts) < 2 or len(set(counts.values())) != 1:
        return None
    return next(iter(counts.values()))


def classify_acquisition_metadata(
    metadata: dict[str, Any],
    *,
    metadata_status: str = "found",
    source_keys: tuple[str, ...] = (),
    image_shape: tuple[int, ...] = (),
) -> AcquisitionMetadata:
    """Classify likely BOLD acquisition type from BIDS sidecar fields."""

    multiband = _as_float(metadata.get("MultibandAccelerationFactor"))
    slice_accel = _as_float(metadata.get("SliceAccelerationFactor"))
    inplane = _as_float(
        metadata.get("ParallelReductionFactorInPlane")
        or metadata.get("ParallelReductionFactorInPlaneRetired")
    )

    text_values = [
        _as_str(metadata.get("PulseSequenceType")),
        _as_str(metadata.get("ScanningSequence")),
        _as_str(metadata.get("SequenceName")),
        _as_str(metadata.get("ProtocolName")),
        _as_str(metadata.get("ImageType")),
    ]
    text = " ".join(value for value in text_values if value)
    factors = {v for v in (multiband, slice_accel) if v is not None}
    timing = _timing_factor(metadata, image_shape)
    text_mb = any(m.group(1) not in ("0", "1") for m in _MULTIBAND_TEXT_RE.finditer(text))
    acquisition_type = "unknown"
    if metadata_status != "found":
        confidence = f"metadata_{metadata_status}"
    elif str(metadata.get("MRAcquisitionType", "")).upper() == "3D":
        confidence = "three_dimensional_acquisition"
    elif any(v < 1 or not v.is_integer() for v in factors) or (
        ("MultibandAccelerationFactor" in metadata and multiband is None)
        or ("SliceAccelerationFactor" in metadata and slice_accel is None)
    ):
        confidence = "invalid_factor"
    elif (
        len(factors) > 1
        or (timing and factors and timing not in factors)
        or (text_mb and (1 in factors or timing == 1))
    ):
        confidence = "conflicting_evidence"
    elif factors:
        acquisition_type = "single_band" if 1 in factors else "multiband_or_sms"
        confidence = "explicit_factor"
    elif timing:
        acquisition_type = "single_band" if timing == 1 else "multiband_or_sms"
        confidence = "slice_timing"
    elif text_mb:
        acquisition_type = "multiband_or_sms"
        confidence = "sequence_text"
    else:
        confidence = "insufficient_evidence"

    return AcquisitionMetadata(
        metadata_status=metadata_status,
        metadata_source_keys=source_keys,
        metadata_json=metadata,
        acquisition_type=acquisition_type,
        acquisition_type_confidence=confidence,
        multiband_acceleration_factor=multiband,
        slice_acceleration_factor=slice_accel,
        inplane_acceleration_factor=inplane,
        repetition_time_s=_as_float(metadata.get("RepetitionTime")),
        echo_time_s=_as_float(metadata.get("EchoTime")),
        magnetic_field_strength_t=_as_float(metadata.get("MagneticFieldStrength")),
        manufacturer=_as_str(metadata.get("Manufacturer")),
        pulse_sequence_type=_as_str(metadata.get("PulseSequenceType")),
        scanning_sequence=_as_str(metadata.get("ScanningSequence")),
        sequence_name=_as_str(metadata.get("SequenceName")),
        protocol_name=_as_str(metadata.get("ProtocolName")),
    )


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _as_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        return "\\".join(str(item) for item in value)
    return str(value)


REFERENCE_MM = round(1.7578125, 3)


def compare_task_spacing(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    """Reclassify stored JSON, including legacy scans, without modifying the audit."""
    # A dataset is eligible only after all its discovered images have a header.
    query = """
        WITH complete AS (
            SELECT dataset_accession FROM s3_objects
            GROUP BY dataset_accession
            HAVING MIN(scan_status='success')=1
        )
        SELECT o.dataset_accession, o.task, o.metadata_status, o.metadata_json,
               h.image_shape, h.native_voxel_size_x_mm, h.native_voxel_size_y_mm,
               h.native_voxel_size_z_mm, h.canonical_voxel_size_lr_mm,
               h.canonical_voxel_size_ap_mm, h.canonical_voxel_size_is_mm, h.qc_flags
        FROM s3_objects o JOIN complete USING(dataset_accession)
        JOIN nifti_headers h USING(key)
        WHERE h.axis_mapping_successful=1 AND (h.qform_code>0 OR h.sform_code>0)
          AND o.task IS NOT NULL AND o.task!='' AND lower(o.task) NOT LIKE 'rest%'
    """
    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "discovery_errors" in tables:
        query += " AND o.dataset_accession NOT IN (SELECT accession FROM discovery_errors)"

    # Require agreement across all task runs sharing a dataset-resolution row.
    groups: dict[tuple[str, float, float, float], set[tuple[str, str, float | None, bool]]]
    groups = defaultdict(set)
    for row in connection.execute(query):
        dataset, _, status, raw, shape, x, y, z, lr, ap, si, flags = row
        if "affine_zoom_mismatch" in json.loads(flags) or None in (lr, ap, si):
            continue
        metadata = json.loads(raw or "{}")
        image_shape = tuple(json.loads(shape))
        acq = classify_acquisition_metadata(
            metadata, metadata_status=status, image_shape=image_shape
        )
        axis = slice_axis(metadata, image_shape)
        spacing = None
        if axis is not None and all(math.isfinite(d) and 0.25 <= d <= 20 for d in (x, y, z)):
            spacing = round(max(d for i, d in enumerate((x, y, z)) if i != axis), 3)
        groups[dataset, lr, ap, si].add(
            (
                acq.acquisition_type,
                acq.acquisition_type_confidence,
                spacing,
                acq.magnetic_field_strength_t == 3,
            )
        )

    cohorts: dict[str, list[tuple[str, float]]] = {
        "single_band": [],
        "single_band_3T": [],
        "single_band_explicit": [],
        "multiband_or_sms": [],
        "multiband_or_sms_3T": [],
    }
    for (dataset, *_), labels in groups.items():
        bands, sources, spacings, field_3t = (set(values) for values in zip(*labels, strict=True))
        if len(bands) != 1 or len(spacings) != 1 or None in spacings:
            continue
        band = next(iter(bands))
        if band not in ("single_band", "multiband_or_sms"):
            continue
        item = (dataset, float(next(iter(spacings))))
        cohorts[band].append(item)
        if field_3t == {True}:
            cohorts[band + "_3T"].append(item)
        if band == "single_band" and sources == {"explicit_factor"}:
            cohorts["single_band_explicit"].append(item)

    results: list[dict[str, Any]] = []
    for name, entries in cohorts.items():
        best: dict[str, float] = {}
        for dataset, value in entries:
            best[dataset] = min(best.get(dataset, value), value)
        for unit, values in (
            ("dataset_resolution", [v for _, v in entries]),
            ("dataset_finest_eligible", list(best.values())),
        ):
            n = len(values)
            finer = sum(v < REFERENCE_MM for v in values)
            ties = sum(v == REFERENCE_MM for v in values)
            results.append(
                {
                    "comparison_group": name,
                    "unit": unit,
                    "reference_max_in_plane_mm": REFERENCE_MM,
                    "n_task_triplets_before_band_and_plane_filters": len(groups),
                    "n_datasets": len(best),
                    "n": n,
                    "n_finer": finer,
                    "n_tied": ties,
                    "n_coarser": n - finer - ties,
                    "percent_finer_or_tied": round(100 * (finer + ties) / n, 3) if n else None,
                    "reference_insertion_rank": finer + 1 if n else None,
                }
            )
    return results


if __name__ == "__main__":
    import sys
    from pathlib import Path

    db = sqlite3.connect(Path(sys.argv[1]).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        print(json.dumps(compare_task_spacing(db)))
    finally:
        db.close()
