"""BIDS sidecar metadata helpers for acquisition-type stratification."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from threading import Lock
from typing import Any, cast

from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError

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


class SidecarIndex:
    """Resolve BIDS inheritance against listed keys, scoped to one dataset."""

    def __init__(
        self, manifest: dict[str, str], client: BaseClient, bucket: str, wait: Callable[[], None]
    ) -> None:
        self.directories: dict[PurePosixPath, list[tuple[frozenset[str], str]]] = defaultdict(list)
        for key in sorted(manifest):
            path = PurePosixPath(key)
            tokens = frozenset(path.name.split("_")[:-1])
            self.directories[path.parent].append((tokens, key))

        @lru_cache(maxsize=256)
        def read(key: str) -> dict[str, Any]:
            wait()
            response = client.get_object(Bucket=bucket, Key=key, IfMatch=manifest[key])
            payload = json.loads(cast(bytes, response["Body"].read()))
            if not isinstance(payload, dict):
                raise ValueError("A BIDS JSON sidecar must be an object")
            return payload

        self._read = read
        # Serialize concurrent cache misses for shared task-level JSON only.
        self._locks = [Lock() for _ in range(64)]

    def load(self, key: str, image_shape: tuple[int, ...]) -> AcquisitionMetadata:
        path = PurePosixPath(key)
        tokens = set(path.name.split("_")[:-1])
        sources: list[str] = []
        for parent in reversed(path.parents):
            matches = [k for required, k in self.directories.get(parent, []) if required <= tokens]
            if len(matches) > 1:
                return classify_acquisition_metadata(
                    {}, metadata_status="ambiguous", source_keys=tuple(sources + matches)
                )
            sources.extend(matches)

        merged: dict[str, Any] = {}
        try:
            for source in sources:
                with self._locks[hash(source) % len(self._locks)]:
                    merged.update(self._read(source))
        except (BotoCoreError, ClientError, OSError, ValueError):
            # A missing override can change the classification. Never use partial metadata.
            return classify_acquisition_metadata(
                {}, metadata_status="error", source_keys=tuple(sources)
            )
        return classify_acquisition_metadata(
            merged,
            metadata_status="found" if sources else "missing",
            source_keys=tuple(sources),
            image_shape=image_shape,
        )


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
    elif len(factors) > 1 or (timing and factors and timing not in factors) or (
        text_mb and (1 in factors or timing == 1)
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
