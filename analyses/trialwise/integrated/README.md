# Integrated checks

This directory contains analysis code and synthetic tests only.
Run the scripts as entry points under Python 3.12 with the trialwise
dependencies, SimpleITK and Matplotlib. Use the frozen helper sources for
the corresponding stages: several earlier releases have modules with the
same name. Include this directory, pass2 (including deck_replay), cardgame,
cardvalue, followup, fieldmap_pilot and pupil helpers on PYTHONPATH as
appropriate. Limit threaded BLAS to one thread per worker. Use a new
restricted output directory O with an export subdirectory. Never commit
any generated files.

- Set H (analysis root), W (screened trial arrays and audit), G (intact
  monetary data), CARD, REC and GAP (monetary releases), MONEY, V3, PRIOR
  and STRIATUM (frozen comparison releases), BEHAV (task logs), FSLDIR,
  HO_PROB and REFS (source atlases and reference masks).
- Run thirds.py before registered.py and count_reading.py. anatomy.py uses
  the frozen rendering helper verify.py. Do not substitute coverage masks
  for anatomical definitions.
- Run regional_check.py for the signed contrasts and estimator bridge.
  Run verification.py with the original scalar classifier helpers, the
  four-run audit in W and the all21 rows of W/export/coverage.tsv.
  The current screen is retrospective, not a registered threshold.
- Run choice_models.py, recover_observer.py and refit_checks.py with the
  same choice histories. The last step also verifies monetary logs. Then
  run active_reference.py for matched uncentered task comparisons, using
  the same O so it can verify totals against export/clock_check.tsv.
  Fit quality alone does not authorize changing neural regressors.
- In the restricted behavioral archive, set HR, GROUPS_FILE and BRIDGE,
  and run offers.py with its own O. Inventory and model files are private.
- Only after reviewing group tables, place them in REVIEW/tables. Set
  TABLES, SCALE_TABLE and VERIFIED to the read-only aggregate sources.
  VERIFIED is the frozen archive including Checks/13_Feedback_products.csv,
  Sampling/preference.tsv and Sampling/prediction.tsv. Input checks use
  the private references, not embedded results.
  Run context_tables.py then review_figures.py. Historical estimates and
  their original inferential families are not replacements for the paired
  tests here.

The private execution record holds the input mapping, history, reviewed
export list and command details. Use pytest on test_integrated.py for
synthetic checks. Do not use trial, run or fold counts as independent
sample sizes.
