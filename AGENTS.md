# Repository Guidelines

The repository includes:

- `psychtoolbox/`: original MATLAB/Psychtoolbox task materials.
- `analyses/bids_reconstruction/`, `analyses/fieldmap_pilot/` and
  `analyses/trialwise/`: study
  workflows. Keep paths, participant labels, logs, images, reports and
  all generated results outside the repository. Only use synthetic data in tests.
- `analyses/openneuro_resolution_benchmark/`: Python tooling for
  characterizing raw BOLD voxel resolution in public OpenNeuro datasets as a
  reviewer-response/contextual analysis.

For Python work:

- Use Python 3.11 or newer.
- Keep the OpenNeuro package in
  `analyses/openneuro_resolution_benchmark/src/openneuro_voxels`.
- Keep raw OpenNeuro NIfTI files, DataLad clones, range-response scratch files,
  and local caches out of Git.
- Treat `analyses/openneuro_resolution_benchmark/results/openneuro_voxel_scan.sqlite`
  and file-level Parquet exports as generated audit artifacts; commit only when
  they are intentionally small.
- The primary statistical unit is dataset accession x unique anatomical-axis
  voxel-resolution triplet, not file, subject, run, echo, or task.
- Full-file retrieval must be opt-in only and must never happen silently during
  a full OpenNeuro scan.

Before committing Python changes, run:

```bash
cd analyses/openneuro_resolution_benchmark
ruff check .
mypy src
pytest
python -m build
```

For study workflow changes also run `ruff check analyses/bids_reconstruction
analyses/fieldmap_pilot` and `pytest -q analyses/fieldmap_pilot` from the root.
For trial-level changes, use the environment in `analyses/trialwise/requirements.txt`
and run `ruff check analyses/trialwise` and `pytest -q analyses/trialwise`.
