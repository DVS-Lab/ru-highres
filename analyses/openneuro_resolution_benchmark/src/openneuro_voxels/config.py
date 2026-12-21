"""Configuration dataclasses for scanner commands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScanConfig:
    database: Path = Path("results/openneuro_voxel_scan.sqlite")
    bucket: str = "openneuro.org"
    region: str = "us-east-1"
    workers: int = 16
    requests_per_second: float | None = None
    max_range_bytes: int = 2 * 1024 * 1024
    retries: int = 3
    timeout: int = 30
    resume: bool = True
    force: bool = False
    fallback: str = "none"
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if min(self.workers, self.max_range_bytes, self.timeout) < 1 or self.retries < 0:
            raise ValueError("Workers, byte limit and timeout must be positive; retries >= 0")
        if self.requests_per_second is not None and self.requests_per_second <= 0:
            raise ValueError("Request rate must be positive")


@dataclass(frozen=True)
class OutputConfig:
    results_dir: Path = Path("results")
    figures_dir: Path = Path("figures")
    round_decimals: int = 3
    sensitivity_min_files: int = 2
    sensitivity_min_dataset_percent: float = 5.0
