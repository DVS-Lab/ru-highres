# Results

This directory is reserved for generated OpenNeuro voxel-resolution outputs.

Small aggregated CSV/JSON summaries may be committed when they document a
pilot or release. Large audit artifacts such as complete SQLite databases and
file-level Parquet exports should be attached to a versioned GitHub Release
instead of committed to Git.

The committed tables are a six-accession pilot only. For the full evidence
rules and reference definition see the [analysis README](../README.md).
`dataset_resolution_single_band_summary.csv` includes resting-state scans.
`task_reference_rankings.csv` compares non-rest task resolutions and
`single_band_reference_rankings.csv` is its single-band subset.
The 25 full-image validation comparisons are from the earlier June pilot.
