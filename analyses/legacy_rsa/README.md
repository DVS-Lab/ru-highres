# Historical representational similarity analysis

[Shen et al., preprint v1](https://doi.org/10.1101/2024.09.20.614186)
cites [Xinxu Shen's repository](https://github.com/KarenShen21/ru-highres/tree/35b1afb9316af322578a0f4065339f9d207c97d0).
The Psychtoolbox sources and preregistration figures in the lab repository
match those upstream files. [RSA_post.ipynb](RSA_post.ipynb) contains the
public notebook's source cells under the same MIT license, without saved
outputs, participant labels, execution state or workstation paths.

For historical inspection in Jupyter, set `RU_PROJECT` to a private copy of
the archive with `masks/` and `derivatives/fsl/`, and `RU_COHORT` to a
reviewed list of numeric participant suffixes, one per line. The notebook
uses nltools and Nilearn. Its original environment is not locked. Use a
private working copy and never commit the executed notebook.

## What needs reproduction

- Sections 2.2 and 2.3 describe subjective feedback bins. The public notebook
  loads four affective model-01 and four informative model-03_subj level-two
  **Z maps**, despite the beta terminology in section 2.8. Its labels alone
  do not prove which regressors entered the submitted figures. Inspect EVs
  and contrasts. Do not substitute objective probabilities for these bins.
- The notebook compares group-averaged similarities to task membership
  matrices. It does not establish the individual, across-run magnitude test
  in Figure 1D or all statistics in Figures 3 and 4. Preserve independent
  runs when rebuilding that analysis. Check within-participant comparisons
  and their degrees of freedom against the actual statistical code.
- Check original stimulus logs against the implementation before finalizing
  methods. CardGameTask.m specifies 40 trials/run; BonusTask.m defines 12
  questions. Section 2.2 says 45 for both. A display duration of 1 second
  (Figure 1) and a modeled duration of 750 ms (section 2.7) are different
  quantities; verify both using timing files and design matrices.
- The public code resamples the masks to a background image and thresholds
  them. Check template and functional spaces, interpolation, common voxels
  and the applied FEAT mask. A shared image shape does not establish alignment.

The archival working copies and original FEAT outputs are separate sources.
Do not infer their identity from the public notebook filename or execute old
batch scripts against an archive in place.

## Archived working sources

These are **non-executable reference copies**, not instructions to rerun a
pipeline. The study archive has no revision history identifying a submission
snapshot. The first group is from the lab's ru-highres Code archive, distinct
from the public notebook above. The second group is from a separate earlier
single-trial project; its authorship, inclusion list and processing chain should
not be assumed identical to Shen et al. Original filenames are noted inside.

- Behavior: [point feedback](source/aff_wsls.md), [subjective bins](source/Subj_prob_inf.md)
  and [objective bins](source/Obj_prob_inf.md). Check the time direction of
  `shift()`, the different runs used for the two tasks and the unit of inference.
  A [separate MATLAB analysis](source/earlier_behavior.md) from the earlier
  high-resolution behavioral archive checks the next observed choice.
- Imaging: [RSA](source/RSA.md), [RSA_new](source/RSA_new.md),
  [archived RSA_post](source/RSA_post.md), [image merging](source/merge_images.md)
  and [statistic organization](source/zstat_organization.md). In particular,
  RSA_new includes non-subjective model filenames and independent-sample
  tests for repeated observations. Neither choice should be silently inherited.
- Supporting code: [event, confound and image helpers](source/event_and_image_helpers.md)
  and [FEAT and preprocessing](source/FEAT_and_preprocessing.md). Model 02
  separates target feedback from other feedback. Check design columns,
  onsets, smoothing, input series and registration before using an estimate.
- Earlier decoding: [data preparation](source/decoding_MK_data_files.md),
  [masks](source/decoding_How_to_make_some_masks.md),
  [MVPA](source/decoding_MVPA.md), [pairwise tests](source/decoding_ASANA_tests.md)
  and [regression](source/decoding_SVR.md). These are historical explorations,
  not evidence for the current cohort or the new held-out-run analysis.

Notebook code blocks are numbered in nonempty source order. Outputs,
non-code cells, run lists, participant examples, embedded numerical results,
private paths and destructive cleanup were omitted or replaced by placeholders.
Shell and Python helpers are grouped by purpose. Keep access-controlled
originals for exact provenance. The unrelated guessing game, scratch files,
editor backups, trial tables, recordings, atlases and derivatives are not bundled.
