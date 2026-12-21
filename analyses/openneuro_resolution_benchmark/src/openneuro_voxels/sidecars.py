"""Index and merge BIDS JSON sidecars for a public OpenNeuro dataset."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache
from pathlib import PurePosixPath
from threading import Lock
from typing import Any, cast

from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError

from openneuro_voxels.acquisition import AcquisitionMetadata, classify_acquisition_metadata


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
