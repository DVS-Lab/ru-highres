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
