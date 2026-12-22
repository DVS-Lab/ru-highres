# Rutgers High-Resolution Reward fMRI

This repository supports the manuscript:

**[Differential representations for affective and informative components of
reward in the striatum and hippocampus](https://doi.org/10.1101/2024.09.20.614186)**

The study uses high-resolution task fMRI and representational similarity
analysis to examine affective and informative reward representations in
subcortical regions, especially dorsal/ventral striatum and anterior/posterior
hippocampus.

The functional acquisition used 3T single-shot T2*-weighted EPI, GRAPPA R=2,
TR=2000 ms and TE=28 ms. Native task headers give a 128 x 128 x 30 grid with
1.7578125 x 1.7578125 x 1.8 mm spacing. Scanner protocol metadata indicate a
225 mm in-plane field of view and 1.8 mm slice thickness. The benchmark
compares nominal in-plane sampling, not effective resolution after processing.

## Repository Layout

- [Manuscript questions](docs/reward-questions.md): relationship to the
  earlier card-game study and interpretation of the feedback analyses.
- `psychtoolbox/`: MATLAB/Psychtoolbox task code.
- `docs/prereg/`: preregistration figures.
- [Historical RSA](analyses/legacy_rsa/README.md): source notebook, provenance,
  and distinctions between the available code and preprint.
- [Trial-level analyses](analyses/trialwise/README.md): behavioral timing,
  computational models, single-trial estimation and exploratory decoding.
- [Paired behavioral checks](analyses/pupil/README.md#paired-task-contrast):
  task structure and subsequent choice, using the full behavioral cohort.
  Eye tracking and joint pupil models are separate exploratory work, outside
  the manuscript analysis. Tracking quality does not determine inclusion.
- [BIDS reconstruction](analyses/bids_reconstruction/README.md):
  manifest-based conversion and verification for the archived cohort.
- [Fieldmap processing](analyses/fieldmap_pilot/README.md): single-participant
  GRE pilots, padded cohort preprocessing and regional quality checks. Study
  data, private configuration and participant-level results stay out of Git.
- `analyses/openneuro_resolution_benchmark/`: reproducible OpenNeuro analysis
  used to contextualize the study's BOLD spatial resolution for reviewer
  response and future figures.

## OpenNeuro Resolution Benchmark

The OpenNeuro benchmark is intentionally organized as a supporting analysis,
not as the identity of this repository. It scans raw public BOLD NIfTI headers
from OpenNeuro without full-file downloads under normal operation, aggregates
to one observation per dataset x unique spatial-resolution triplet, and
generates figures/tables for comparing this study's acquisition with public
datasets.

The [benchmark README](analyses/openneuro_resolution_benchmark/README.md)
describes the primary histograms and separate task comparisons by slice
acceleration, field strength and evidence source. The committed results are a
small validation pilot, not a full OpenNeuro rank.

## Study provenance

This is the lab repository for the reanalysis. The preprint cites
[Xinxu Shen's original code](https://github.com/KarenShen21/ru-highres).
Keep the historical analysis separate from new exploratory models.
Do not commit participant lists, images, behavioral tables or notebook outputs.
