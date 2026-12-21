# OpenNeuro BOLD Voxel Resolution Benchmark

This analysis contains a reproducible Python workflow for characterizing the
spatial voxel resolution of raw BOLD fMRI NIfTI files in public OpenNeuro
datasets. It is a supporting analysis for the Rutgers high-resolution reward
fMRI manuscript, intended to contextualize reviewer concerns about whether the
study's acquisition should be considered high resolution.

The central analysis unit is not a file, subject, run, echo, or task. The
primary unit is:

```text
OpenNeuro dataset accession x unique anatomical-axis voxel-resolution triplet
```

This avoids grossly overweighting large datasets. A dataset with 600 raw BOLD
files at 2.0 x 2.0 x 2.0 mm contributes one histogram observation. A dataset
with two genuinely different BOLD resolutions contributes two observations.
Repeated subjects, sessions, runs, echoes, parts, reconstructions, and tasks
collapse when the anatomical-axis resolution triplet is the same.

## What Is Scanned

The scanner reads public anonymous OpenNeuro S3 objects from:

```text
bucket: openneuro.org
region: us-east-1
```

Included files are raw BIDS functional NIfTI images matching:

```text
*_bold.nii
*_bold.nii.gz
```

The path must contain a raw BIDS `func/` directory. The scanner excludes
`derivatives/`, `sourcedata/`, `code/`, `stimuli/`, `phenotype/`, hidden Git or
DataLad paths, CIFTI derivatives, SBRefs, and non-BOLD suffixes.

## Header Strategy

Normal scans do not issue full-object GET requests for NIfTI images. For
`.nii.gz` objects, the scanner requests bytes from the beginning of the object,
decompresses only enough of the gzip stream to parse the NIfTI header, and
retries progressively larger byte ranges up to the configured maximum. For
uncompressed `.nii` files, it requests only enough bytes for a NIfTI-1 or
NIfTI-2 header.

NiBabel parses both NIfTI-1 and NIfTI-2 headers, including little- and
big-endian headers. Native spatial zooms come from `header.get_zooms()[:3]`.
The best available affine is used with NiBabel orientation utilities to map
native dimensions to RAS anatomical axes:

- `voxel_size_lr_mm`
- `voxel_size_ap_mm`
- `voxel_size_is_mm`

If the affine cannot be mapped reliably, native-axis measurements are retained
for audit/supplementary summaries, but those files are excluded from the
primary anatomical-axis histograms.

## Install

From this directory, use Python 3.11 or newer:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock -e ".[dev]"
```

## Commands

Discover raw BOLD objects without reading headers:

```bash
openneuro-voxels discover \
  --database results/openneuro_voxel_scan.sqlite \
  --dataset ds000001
```

Scan discovered objects with resumable state:

```bash
openneuro-voxels scan \
  --database results/openneuro_voxel_scan.sqlite \
  --workers 16 \
  --resume
```

Run the full pipeline (not the pilot). This replaces the tables and figures in
this working directory; use a separate checkout or clean output directory:

```bash
openneuro-voxels all \
  --database results/openneuro_voxel_scan.sqlite \
  --workers 16 \
  --resume
```

Regenerate outputs from an existing SQLite audit database:

```bash
openneuro-voxels aggregate --database results/openneuro_voxel_scan.sqlite
openneuro-voxels report --database results/openneuro_voxel_scan.sqlite
openneuro-voxels plot --summary-csv results/dataset_resolution_summary.csv
```

Explicit full-file validation is opt-in:

```bash
openneuro-voxels validate \
  --database results/openneuro_voxel_scan.sqlite \
  --sample-size 25 \
  --seed 20260616 \
  --output-csv results/validation_sample.csv
```

## Outputs

Generated outputs are written to `results/` and `figures/`.

Primary tabular outputs:

- `results/dataset_resolution_summary.csv`
- `results/dataset_resolution_summary.parquet`
- `results/dataset_resolution_sensitivity.csv`
- `results/dataset_resolution_single_band_summary.csv`
- `results/single_band_reference_rankings.csv`
- `results/task_reference_rankings.csv`
- `results/common_resolution_triplets.csv`
- `results/scan_summary.json`
- `results/file_level_errors.csv`

Large audit outputs are intentionally ignored by Git for full scans:

- `results/openneuro_voxel_scan.sqlite`
- `results/file_level_headers.parquet`

Primary plots:

- `figures/hist_voxel_size_lr.{png,pdf}`
- `figures/hist_voxel_size_ap.{png,pdf}`
- `figures/hist_voxel_size_is.{png,pdf}`
- `figures/hist_voxel_size_all_dimensions.{png,pdf}`
- `figures/common_resolution_triplets.{png,pdf}`
- `figures/resolutions_per_dataset.{png,pdf}`

The primary histograms use `dataset_resolution_summary.csv`. Each row has
weight one. They are not weighted by number of files, subjects, runs, echoes, or
tasks.

## Acquisition-Type Stratification

Discovery indexes actual BOLD JSON keys and ETags. For each image we look for
matching entity subsets in ancestor directories, including echo-specific files.
We merge from root to leaf per the [BIDS inheritance rules](https://bids-specification.readthedocs.io/en/stable/common-principles.html#the-inheritance-principle).
Multiple matches on the same level are ambiguous. Failed, ambiguous or missing
metadata cannot establish band type. Rerun discovery first on pre-v3 databases;
it will invalidate legacy labels, refresh changed JSON, and retain unchanged
successful headers. For a new snapshot, use a separate database. Discovery
refreshes only the accessions that it visits.

The [BIDS multiband factor](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#slice-acceleration)
is optional. Missing evidence is **not** evidence for single-band acquisition.

- Explicit: MultibandAccelerationFactor or SliceAccelerationFactor equal to 1
  indicates single-band, and an integer above 1 indicates multiband.
- Inferred: a complete slice timing vector with unique times suggests single-band;
  uniform repeated times in at least two groups suggest simultaneous slices.
  Times must be nonnegative and below TR if given. SliceEncodingDirection
  identifies the slice axis; otherwise the timing length must match just one
  spatial dimension. Timing precision and metadata errors can affect inference.
- Sequence text suggestive of SMS can flag possible multiband data. Contradictions
  between band evidence, 3D acquisitions, invalid factors, or insufficient
  information stay unknown. In-plane acceleration is recorded separately.

The single-band summary retains homogeneous primary triplets across all tasks.
The separate task comparison (task_reference_rankings.csv) reclassifies stored
JSON, not old group labels. It uses datasets with all discovered headers parsed,
no outstanding discovery error, and task labels not starting with "rest"
(case-insensitive). This is a proxy for task fMRI, not a curated task list.
It groups eligible task files by dataset and anatomical triplet, excludes
unknown/mixed band or unresolved/inconsistent in-plane measurements, and
compares the **larger** of the two native in-plane spacings to 1.7578125 mm,
rounded to 1.758 mm at the same 0.001 mm precision as the comparison data.
No native slice axis or anatomical plane is assumed. The ranking additionally
excludes axes outside 0.25 to 20 mm; the primary histograms retain flagged
implausible values. This is nominal sampling, not measured resolving power.

For each band group the table reports dataset-resolution rows and a sensitivity
analysis using the finest eligible resolution per accession. The 3T subsets
require reported 3T on every contributing file. The explicit single-band subset
requires a reported factor of 1. The reference insertion rank is one plus the
strictly finer count; ties are separate. Empty groups have no rank. Groups
can overlap. The single_band_reference_rankings.csv file contains just the
single-band subsets. Neither these data nor a difference between groups
establishes the effect or cost of acceleration.

## Current Pilot Provenance

**Pilot only, not a population ranking.** On 2026-12-21 UTC the scanner
(version 0.1.0, commit b27aa42) listed the then-current public S3 tree for
six accessions. Aggregation and reporting used c4113d7. To reproduce against
the live tree from this directory, use a fresh pilot database:

```bash
openneuro-voxels all --database results/pilot.sqlite --workers 8 \
  --requests-per-second 24 --resume \
  --dataset ds000001 --dataset ds000005 --dataset ds000102 \
  --dataset ds000117 --dataset ds000210 --dataset ds000246
```

Five datasets contained raw BOLD; ds000246 had none. All 757 headers parsed
(0 failures, 6,201,344 ranged bytes, no QC flags). Three datasets had a single
resolution and two had multiple resolutions, yielding eight primary rows.
The primary histogram inputs are unchanged from the June pilot; an additional
ds000117 file collapsed into an existing triplet. The scanner found JSON for
all files, including six shared echo-specific JSON files for ds000210.
609 images were consistent with single-band timing; 148 were indeterminate.
Only two datasets contributed to the inferred single-band task comparison.
There were no explicit single-band comparators. The pilot cannot establish
where the study ranks across OpenNeuro.

Rerunning scan --resume requested zero objects. An offline test also interrupts
an active scan after four committed objects and checks that only the final object
is requested on restart, with no duplicate records.

## Validation

The earlier June 2026 pilot explicitly downloaded 25 randomly sampled images
(seed 20260616) into temporary storage. All 25 sets of partial-header zooms
matched NiBabel's full-file reads to within 1e-6 mm (maximum difference 0).
See results/validation_sample.csv. This validates header extraction for that
sample, not subsequent metadata inference or the entire current bucket.
No full NIfTI downloads were used to refresh the pilot.

## Aggregation Rules

The primary grouping triplet is the canonical rounded anatomical-axis triplet:

```text
voxel_size_lr_mm x voxel_size_ap_mm x voxel_size_is_mm
```

Values are rounded to 0.001 mm for grouping. Unrounded minima and maxima are
reported for each group. Multiple tasks with the same resolution collapse to one
row. Multi-echo data at one resolution collapse to one row. Different
resolution triplets in the same dataset remain separate, even when voxel volume
is equal.

The sensitivity summary excludes groups represented by only one file or by less
than 5% of a dataset's BOLD files. It is supplementary and does not replace the
complete primary summary.

## Inspecting Failures

Failed header reads are recorded in SQLite and exported to:

```text
results/file_level_errors.csv
```

Failures are stored with dataset accession, key, error class, message,
compressed bytes retrieved, retry count, and timestamp. A malformed or
unavailable object does not stop the full scan.

## Methods

We enumerated public OpenNeuro S3 prefixes matching `ds[0-9A-Za-z]+/` and
recursively listed objects within selected dataset prefixes. Objects were
retained when their paths matched raw BIDS functional BOLD NIfTI files and did
not occur under excluded derivative, source, code, stimulus, phenotype, hidden,
or non-functional paths. For each retained object, we requested a byte range
beginning at byte zero. Gzip-compressed NIfTI files were decompressed only until
the NIfTI header could be parsed; uncompressed NIfTI files were parsed directly
from the header bytes. NiBabel header classes extracted NIfTI version, image
shape, zooms, qform/sform codes, affine information, and orientation. Native
voxel dimensions were mapped to RAS anatomical axes using the best available
affine. File-level records were stored in SQLite with key, ETag, LastModified,
BIDS entities, retrieval metadata, header fields, QC flags, and errors.
Dataset-level summaries collapsed files to one row per dataset accession and
unique rounded anatomical-axis spatial-resolution triplet. Histograms used those
dataset-resolution rows as equally weighted observations.

## Limitations

OpenNeuro S3 represents the public object tree at scan time; datasets can change
afterward. Ambiguous, missing, singular, or internally inconsistent affines are
flagged and excluded from primary anatomical-axis histograms unless a documented
fallback rule is applied. Malformed headers, unavailable objects, throttling, or
transient network failures are recorded as file-level errors rather than
terminating the scan. Full-file downloads are intentionally disabled during
normal scans and are available only through the explicit validation command.
