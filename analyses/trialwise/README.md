# Trial-level reward analyses

Separate the [archived analysis](../legacy_rsa/README.md) from these exploratory
checks. Do not replace the historical bins with model estimates in a reproduction.
No behavioral tables, participant identifiers, recordings, images, derived
patterns, or scores belong in this repository.

## Reproduce the checks

Use Python 3.12 in a separate environment. Install `requirements.txt` (direct
dependencies for the Linux pilot). Run here with absolute private paths.
`PROJECT` contains the original EVfiles and derivatives/fsl directories,
`BIDS` is the reconstructed dataset and `BEHAVIOR` is the original MATLAB log
root with one numeric directory per participant. Use new outputs each time.

```bash
umask 077
python -m pytest -q
python verify_events.py "$PROJECT" "$BIDS" "$BEHAVIOR"
python feedback.py "$PROJECT" "$PRIVATE/transitions.json"
python choices.py "$PROJECT" "$PRIVATE/choice-models.json"
```

- Verify 40 trials per run, including misses. Compare deck order, choice,
  feedback and onset (1 ms tolerance) to the logs. Count model-02 FEAT
  directories by run. Directory counts alone do not verify the old estimates.
- Reconstruct the old subjective levels by incrementing deck-outcome counts,
  duplicating each count on the choice and feedback rows before average-tie
  percentile ranking, and carrying each pair's last bin forward as its
  starting count in run two. Verify labels and onsets against saved bins.
- Historical reproduction: drop missed trials, compare each choice with the
  **previous** answered choice, mark the first as not repeated, then group
  by **current** feedback. Reproduce the pooled point ANOVA (run one) and
  numerical bin trend (both runs). These do not estimate how feedback
  affects a subsequent choice. Do not interpret pooled trials as participants.
- Forward analysis: after feedback at t, did the immediately following choice
  repeat the deck? Never cross a miss or run boundary. Compare level four
  minus one within person, with unadjusted descriptive t intervals. Report
  both run selections, both sample definitions and identical transitions
  labeled before versus after the second choice. The trial-order control
  predicts high vs low using the second vs first half of each run.
- Behavioral cohort: archived subjective tables (21 people). Imaging cohort:
  archived FSL directories (19). Confirm historical exclusions separately.

## Candidate predictors

[Smith, Rigney & Delgado (2016)](https://doi.org/10.1038/srep20093) used
three outcomes and scheduled no-feedback trials. Its supplement (pp. 1-2)
defines surprise from the history of the chosen deck. Here there are four
possible outcomes per task. A symmetric Dirichlet prior with one count per
outcome starts each deck at 1/4. Only observed feedback updates that deck.
History carries across runs of the same task. This is a simple subjective
observer, not the shuffled finite-deck generator or fitted individual beliefs.

| Quantity | Calculation | Interpretation |
|---|---|---|
| Points | Displayed amount | Value proxy, confounded with digit identity |
| Expected points | Pre-outcome predictive mean | Learned expectation for the chosen deck |
| Signed error | Points minus expectation | Value relative to expectation, not measured affect |
| Predictive probability | (Prior occurrences + 1) / (prior deck observations + 4) | Commonness before updating |
| Surprise | Negative log base two of that probability | Unexpectedness in bits |
| Belief update | KL from posterior Dirichlet to prior Dirichlet, in bits | Change in deck beliefs, not monetary utility |

See [O'Reilly et al. (2013)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3780876/)
on distinguishing surprise from updating. The historical bins use the whole
run and are not prospective probabilities. The model above computes the
predictive distribution before observing the current outcome; online outcomes
are never used to refit a model on the held-out participant.

`choices.py` holds out each participant in turn, fitting the scaler and fixed
logistic regression on the others. Controls include run, linear/quadratic
position, response latency, prior repetition, exposure, chosen deck and, for
information, letter identity. Compare mean within-person log losses on
identical eligible transitions. Positive gain means lower held-out loss.
These are descriptive checks, not nested model selection or group inference.
Test bonus choices separately if available. Staying is not a necessary
consequence of learning. Never pool the two task versions without accounting
for their different outcomes, deck distributions and missing feedback.

## Single-trial pilot

Requires a reviewed participant with all four corrected, unsmoothed
`space-T1w` runs on one grid, masks and confounds from the
[fieldmap pilot](../fieldmap_pilot/README.md). Use its `MASKS`, `ATLAS`
and `BRIDGE` inputs, existing normalization transform and original fMRIPrep
masks. The padded extraction is a separate diagnostic, not a pipeline change.

```bash
python pilot.py "$DERIVATIVES/$SUB" "$BIDS" "$MASKS" "$ATLAS" "$BRIDGE" "$PRIVATE/new-pilot"
```

1. Use the anatomical study ROIs and the intersection of the four exported
   functional masks. Save the voxel indices, affine and ROI membership.
2. Estimate one feedback response per answered trial, independently by run,
   using [least squares separate](https://nibetaseries.readthedocs.io/en/stable/betaseries.html).
   Use actual event durations, slice-time reference, integrated double gamma
   HRF, percent signal change, an intercept, pooled decisions, separate misses,
   six motion parameters, FD (first frame zero), six combined aCompCor terms,
   cosines and available nonsteady/motion outliers. Ordinary least squares,
   not FILM prewhitening. Check residual degrees of freedom and motion.
3. Write aligned events and trial-by-voxel betas for each task. Remove each
   pattern's spatial mean within ROI. Fit standardized ridge regressions
   (penalty = feature count) in one run and evaluate in the other, then reverse.
   Compare controls alone to a second stage predicting residual targets from
   residual patterns. Fit scalers and nuisance regressions on training data
   only, following [cross-validated confound regression](https://www.sciencedirect.com/science/article/pii/S1053811918319463).
   Controls: trial, trial squared, latency, feedback-window FD, deck exposure,
   deck, letter for informative targets and digit for signed error.
4. Inspect `qc.json` for run QC and baseline minus augmented MSE. Scores from
   different targets have different units. With learning carried between
   runs, reverse folds are a diagnostic, not a prospective forecast. Repeat
   with independent run histories before interpreting generalization.

This pilot checks feasibility. Do not select ROIs, thresholds or targets by
the observed scores. A full analysis needs independent motion and coverage
rules, trial reliability checks, temporal controls, within-person comparisons
and an explicit multiplicity plan. Scores do not distinguish affect from
visual cues. Trial-level pupil measures would require synchronized recording,
blink/gaze, luminance, and missingness checks and are not measures of valence.

## Padded cohort first levels

This is a separate run of the models on the padded preprocessing batch
(`BATCH`), not a rerun of the pilot decoder. The inputs are the private
`participants.json`, `refs/` and `jobs/` from the
[fieldmap workflow](../fieldmap_pilot/README.md). Once all four event files
per person are staged, freeze the actual scan order from the MATLAB logs
and check the reconstructed historical labels against the archive:

```bash
umask 077
python - "$BATCH" "$PROJECT" "$BEHAVIOR" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from feedback import TASKS, check, trials
sys.path.insert(0, "../pupil")
from sampling import verify

batch, project, behavior = map(Path, sys.argv[1:])
orders = {}
for sub in json.loads((batch / "participants.json").read_text()):
    orders[sub] = {}
    for task in TASKS:
        rows = trials(batch / "jobs" / sub / "pilot/input" / sub, task)
        old = trials(project / "EVfiles" / sub, task, archive=True)
        np.testing.assert_allclose(rows.legacy_level, old.legacy_level, equal_nan=True)
        orders[sub][task] = verify(behavior / sub.removeprefix("sub-"), task, rows)
    check(sorted(orders[sub].values()) == [1, 2], "Invalid task order")
root = batch / "first-level"
root.mkdir(mode=0o700)
for name in ("logs", "scratch", "results"):
    (root / name).mkdir()
(root / "order.json").write_text(json.dumps(orders, indent=2))
PY
```

From this directory on Linux, start the queue in a dedicated tmux session:

```bash
export BATCH
tmux -L ru-firstlevel new-session -d -s estimates \
  'umask 077; nice -n 8 python -B -u estimate_queue.py "$BATCH" --workers 2 >>"$BATCH/first-level/logs/queue.log" 2>&1'
```

Check `first-level/status.json` and per-subject logs. By default only completed jobs
with no automated review flags, successful preprocessing, four padding
records, four checked 326-volume runs and at least 80% common T1w coverage
in each of the five QC masks are eligible. This is not visual approval or
a final motion exclusion rule. The queue waits for available memory and
disk, follows preprocessing until batch exit or 48 hours, and publishes
finished directories by rename. Restart the queue with the same inputs to
resume; inspect review, error or blocked cases separately. Never reuse a
results directory after changing inputs or model definitions.

### Optional region-specific release

Use a separate private batch with fresh queue locks, status and exit files.
Preserve the original job records. Stage the same participant list, order,
references and job inputs. In each **new** job directory retain the original
coverage, reviews and run checks. If a supervisor stopped before recording QC,
require successful processing and repeat both `verify.py` and `padded_qc.py`
before recording the new completion state. Do not waive technical failures.
Only reuse previously checked fits for unchanged, fully eligible grids;
keep all new summaries and queue writes outside the original batch.

After reviewing the coverage-only holds, generate the opt-in manifests
before starting any analysis queue, in a batch with no old manifests:

```bash
python - "$BATCH" <<'PY'
import json, sys
from pathlib import Path
from estimates import eligibility, roi_policy
from feedback import check

root = Path(sys.argv[1])
for sub in json.loads((root / "participants.json").read_text()):
    job = root / "jobs" / sub
    policy = roi_policy(job)
    with (job / "roi_eligibility.json").open("x") as f:
        json.dump(policy, f, indent=2, allow_nan=False)
    check(eligibility(job) == "ready", "Hold for review")
PY
```

The inclusion threshold stays at 80% of the anatomical ROI in the
intersection of all four T1w masks. Reviews must match precisely the failed
study regions; the extra accumbens QC mask must still pass. The policy is
recomputed on admission. `grid.npz` lists excluded names and contains no
membership arrays for them. Analyze each remaining ROI independently.
Report sample sizes per ROI; a contrast with a missing component is missing,
not zero. `continuous/roi_summary.tsv` uses available observations per ROI;
the four-region median in `summary.tsv` still requires all four. Whole-slab
fits, visual controls and searchlights apply their own voxel-support checks.

Within each private `first-level/results/<subject>/`:

- `grid.npz`: T1w voxel indices, affine, shape, and membership in anterior
  and posterior hippocampus and dorsal and ventral striatum. All four runs
  must cover a voxel. The extra accumbens comparator is for QC only.
- `<task>_conditions.npy`: run by level by voxel (2 by 4 by V). Within
  each run fit the four feedback regressors jointly: point amounts or
  historical subjective letter bins, ordered 1 to 4. Save the condition
  model residuals separately per run (`<task>_<run>_residuals.npy`).
- `<task>_betas.npy`: answered trial by voxel, LS-S as above.
  `<task>_events.tsv` has zero-based `beta_row`, within-task run, original
  trial and actual scan (1-4). Both tasks are within person. The exploratory
  letter evidence shift (`shift_pp`) is a behavioral annotation only.
  No eye recordings or eye-based exclusions enter these fits.
- `qc.json`: voxel counts, run order, motion, nuisance terms, trial counts,
  ranks and residual degrees of freedom.

Both fits use the pilot's unsmoothed percent-signal OLS and nuisance model.
These are ROI estimates, not the original FEAT statistics, whole-brain
maps, RSA similarities or cross-validated MVPA scores. Keep runs separate
and review motion, level balance and reliability before group analysis.

## Cross-run reliability and design audit

Run from here in the same environment after the first-level queue has
written its status. Omit `--watch` to audit current completions once.

```bash
export BATCH
tmux -L ru-firstlevel new-session -d -s reliability \
  'umask 077; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python -B -u reliability.py "$BATCH" --watch >>"$BATCH/first-level/logs/reliability.log" 2>&1'
```

The watcher polls once per minute, requires completed estimates and
rechecks eligibility. It never changes first levels or QC. Each subject's
results appear by rename under `first-level/reliability/`. Check the log
for failures and restart to retry missing results with unchanged inputs.
The watcher stops when first levels reach terminal states or the parent
queue writes its exit marker. Inspect the parent status if interrupted.

For answered trial i, the literal LS-S model at each voxel is:

```text
y = intercept + b_i F_i + b_other sum(F_j, j != i)
    + b_decision D + b_miss M + Z gamma + error
```

F is a 1 s outcome, D pools all answered choices through confirmation,
and M pools missed choices over their recorded durations (absent if none).
The archived event-file latency (also called RT below) includes the 750 ms
confirmation after the button press. The separate response window is 2.5 s;
the miss EV lasts 3.25 s. A constant shift in a covariate with an intercept
does not change its span, but shortening a convolved boxcar changes the GLM.
Each is convolved with the integrated double-gamma HRF at slice-time
corrected sampling times. Z is the nuisance matrix above. No waiting-phase
regressor, condition modulator or temporal prewhitening is used. Only
b_i is retained per fit. The audit checks each saved voxel coefficient
against explicit target-versus-others OLS and also checks the four-level
joint fit. The LS-A sensitivity fit replaces both feedback columns with
one column per answered trial in one GLM; other columns stay fixed.
LS-A estimates are saved separately as `<task>_<run>_lsa_betas.npy`
(rows of the corresponding task event TSV filtered to that run, columns in
the original grid order). The original LS-S arrays are unchanged.
Per-run `*_diagnostics.tsv` records trial, onset, interval since the
previous answered outcome and both target variance inflation factors
(centered target sum of squares times squared OLS weight norm). These
measure design collinearity under OLS, not autocorrelation or reliability.
For every run, inspect `*_lss.tsv` (first answered target), `*_lsa.tsv`
(all targets), `*_timing.tsv` and `audit.json` for column counts, first
sample time, maximum LS-S target VIF and maximum absolute beta discrepancy.

The cumulative `scores.tsv` has one row per participant, task, model
and ROI. Compute four level patterns independently per run: means of
LS-S or LS-A betas by historical level, or joint condition coefficients.
These are repeated levels, not matched trials. Each task has one run pair.

- `centered_r`: subtract each level's spatial mean and then each voxel's
  mean across the four levels within run. Pearson-correlate the flattened
  level-by-voxel arrays across runs with equal level weighting.
- `mean_r`: spatial correlation of the two equal-weight mean feedback maps.
- `slope_r`: spatial correlation of [-3, -1, 1, 3] contrast maps.
- `rdm_rho`: Spearman correlation of the six corresponding upper-triangle
  entries of within-run correlation-distance matrices (1 minus spatial r).

Undefined correlations are missing, not zero. Distances share levels and
voxels are spatially dependent. Scores are descriptive, not independent
observations, subject exclusion criteria or model-selection thresholds.
Subjective bins may change meaning across runs. This does not measure
single-trial test-retest reliability or validate continuous information scores.

## Whole-brain FEAT comparison

`feat_lsa.py` runs FSL FEAT's first-level **statistics stage** only
(tested with FSL 6.0.7.17). It needs the completed padded batch, LS-A
design audit and saved Python LS-A betas above. Set `FSLDIR` and source
the FSL environment. Run here on Linux with the same Python requirements
and absolute private paths without spaces. Use a fresh output root:

```bash
umask 077
mkdir -p "$BATCH/feat-lsa/logs"
export BATCH FIRST SECOND FSLDIR
tmux -L ru-feat new-session -d -s cohort \
  'umask 077; . "$FSLDIR/etc/fslconf/fsl.sh"; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 10 python -B -u feat_queue.py "$BATCH" "$FIRST" "$SECOND" --workers 4 >>"$BATCH/feat-lsa/logs/cohort.log" 2>&1'
```

The two pilot labels must be cohort members. Up to eight runs can execute
in parallel, with staggered starts, at least 20 GiB available RAM and over
140 GiB free disk at admission. Neither pilot scores nor effect sizes
gate the cohort. Both pilots must finish all four runs and pass technical
checks. QC review cases are held. The queue waits for audit completion
until the upstream reliability exit marker or a 72-hour limit. Check
`status.json` and per-run logs. Rerun with unchanged inputs to reuse
checked runs; an incomplete directory requires manual investigation.
Never launch a second queue against the same output tree. For a standalone
pilot run before starting the queue, use
`python feat_lsa.py "$BATCH" "$FIRST" affective 1` and wait for completion.

### Specification

- Full unsmoothed T1w BOLD within each exported run mask. Exclude and
  record nonpositive-mean voxels in `nonpositive.nii.gz`; stop on any
  affected comparison voxel, nonfinite signal or loss of 1% or more.
  No additional motion correction, resampling, smoothing or temporal
  filtering. The file named `filtered_func_data` is the masked FEAT input.
- The sampled LS-A columns are those of the Python audit, including
  choice-plus-confirmation durations, misses when present, confounds and cosine drift.
  No separate anticipation term. Demean the columns, omit the intercept
  for FILM and standardize **only** non-outcome columns. Refit OLS on
  matched voxels to check agreement with the saved Python estimates.
- `design.mat` and `design.con` are authoritative VEST files.
  `design.fsf` controls the stats stage, not design generation. Do not run
  `feat_model` or the full pipeline on this control file. The command is
  `feat design.fsf -D "$RUN_DIR" -I 1 -stats`. Check `logs/feat3_stats`
  for FILM prewhitening. Its spatial smoothing of autocorrelation
  estimates is distinct from smoothing the BOLD data.
- Each `<subject>/<task>_<run>.feat/trials.tsv` links answered trials to
  one-based `stats/peN`, unit-contrast `copeN` and `varcopeN` maps in
  scanner signal units (squared for variances). Remaining PEs are nuisance
  terms. Check grid, residual variance coverage, all comparison voxels,
  finite PEs, positive trial variances and ROI COPE agreement before
  writing `checked.json`. `roi_psc.npy` uses 100 times PE divided by
  the run voxel mean, with the original common voxel indexing.

### Paired outputs

Each two-run task yields one row per eligible ROI in `feat-lsa/paired.tsv`
and the participant's `paired.tsv`. Compare `film_centered_r` with
`ols_centered_r` and their paired difference (FILM minus Python LS-A).
Use the same four level labels and voxel sets. The other cross-run metrics
above are also paired; `same_trial_median_r` instead measures agreement
between estimators for the same trial. Whole-brain estimation is not a
whole-brain reliability searchlight. Summarize within participant before
any group inference, accounting for task, ROI, motion and QC holds.

## Visual positive control

The [task display](../../psychtoolbox/CardGameTask.m) presents a centered
digit (1, 2, 3, 4) or letter (D, K, X, Z) at feedback. Test **displayed
identity** separately within each task, not the informative subjective
bins. Use the same Linux and FSL environment as the FEAT comparison.
Run here after staging the cohort and starting the FEAT supervisor:

```bash
umask 077
export BATCH FSLDIR
mkdir -p "$BATCH/visual-control/logs"
tmux -L ru-feat new-session -d -s visual \
  'umask 077; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 12 python -B -u visual_control.py "$BATCH" --watch >>"$BATCH/visual-control/logs/visual.log" 2>&1'
```

Omit `--watch` for one pass. The singleton watcher polls every minute
after each pass until FEAT writes `logs/cohort.exit` or 96 hours elapse.
The final pass includes completed runs. Check the log for failed items;
restart to retry them with unchanged inputs. Never reuse previous outputs
after changing labels, masks, model settings or derivatives.

- **Coverage:** Juelich bilateral V1 + V2 (primary) and Harvard-Oxford
  occipital pole (secondary, overlapping, not a foveal localizer). Use
  the FSL 2 mm max-probability maps at 25%, whose label codes are XML
  indices plus one. Use the same FSL-to-2009c bridge as the study masks.
  Count the full warped ROI on a grid extended by 12 voxels in each
  direction. No extension of measured data. `coverage.tsv` records mask
  counts per run, the four-run intersection and its fraction of the full
  label, including separate hemispheres for V1 and V2. A successful
  preprocessing exit permits a coverage check, not decoding eligibility.
- **Decoding:** require preprocessing QC and two checked FEAT runs of
  the task. Verify PE index, task run, scan, trial, beta row and onset.
  Restrict the common anatomical mask to voxels with positive signal
  means and residual variance in both fits. Convert outcome PEs to
  percent signal change. Remove each trial's spatial mean. Fit voxel
  scaling on training trials only. Regress centered one-hot targets on
  training patterns with ridge penalty equal to feature count. Predict
  the largest score in the other run and reverse. No feature selection
  or tuning on held-out data. Require all four identities in both runs.
- **Readout:** `scores.tsv` gives balanced accuracy (mean recall over
  four classes) averaged equally over both directions, with nominal
  chance 0.25. Compare with 999 paired refits shuffling identities
  within each run and chosen deck. The upper-tail fraction uses a
  plus-one correction. Shuffles preserve deck counts but not temporal
  history; use as descriptive checks, not corrected group tests. See
  per-task `predictions.tsv` for held-out guesses. Cross-run metrics use
  the displayed labels. The generic slope contrast has no ordinal
  interpretation for letters and should be ignored.

Coverage does not establish adequate sensitivity. Digit identity is
inseparable from amount here, and letters can correlate with learned deck
properties. Neither is an independent visual localizer. Do not select
participants, regions or models based on observed decoding.

### Feedback amplitude and character geometry

Use the same checked FEAT pairs, labels and voxels as the identity control.
On the rendering machine, supply a Helvetica regular/bold collection and
generate a private numerical model with `python feedback_pixels.py "$FONT"
pixels.json`. Place only the JSON in a new `$BATCH/visual-checks/` directory
on the analysis host. The model records font digest and renderer versions.
It approximates CardGameTask.m (size 50, regular bounds, bold white text,
216-pixel crop); the common background cancels. These are not captured
screens. Font metrics, rounding and antialiasing may differ.

From the trialwise directory with the same environment as above:

```bash
umask 077
mkdir -p "$BATCH/visual-checks/logs"
export BATCH FSLDIR
tmux -L ru-feat new-session -d -s checks \
  'umask 077; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 12 python -B -u visual_checks.py "$BATCH" --watch >>"$BATCH/visual-checks/logs/checks.log" 2>&1'
```

The watcher polls every minute after each pass. It waits for published
identity scores, checks the feature count and reproduces both mean and
centered pattern correlations before reporting geometry. Run without
`--watch` for a single pass or to retry failures after reviewing logs.
Write the identity process exit status to `visual-control/logs/visual.exit`
when it terminates to trigger a final pass; otherwise polling stops at
96 hours. Check for missing pairs and use a new directory on input changes.

- **Amplitude** (`checks.tsv`): average all answered feedback coefficients
  within a run, divided by voxel mean signal, times 100 and the isolated
  one-second boxcar response peak (~0.209). Report spatial means
  (`peak_1`, `peak_2`), spatial medians and the correlation between maps
  (`map_r`). This is signed fitted peak percent change relative to implicit
  baseline with decisions modeled separately, not a fixation contrast,
  significance test or selective measure of vision.
- **Geometry** (`distances.tsv`): average by displayed symbol in each run,
  remove each pattern's spatial mean, and for each symbol pair multiply
  the run-specific difference patterns voxelwise and average. Retain
  negative cross-products. These are unwhitened cross-run distances in
  squared coefficient units, not crossnobis. Compare with RMS grayscale
  pixel differences using Spearman correlation (`pixel_rho`). The
  descriptive upper tail enumerates all 24 joint label assignments,
  including the observed one. Six dependent pairs, possible deck and
  amount confounding, and an approximate renderer limit interpretation.
  Missing identities prevent geometry but not amplitude estimation.

## Continuous models

These exploratory analyses use no pupil measures. Run in the trialwise
environment with the original behavioral logs, archive and padded batch
defined above. Use a fresh private destination for each version.

```bash
umask 077
export BATCH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python bonus_value.py "$PROJECT" "$BEHAVIOR" "$PRIVATE/choicechecks.json"
python sequence_check.py "$PROJECT" "$PRIVATE/choicechecks.json" "$PRIVATE/replay.json"
mkdir -p "$BATCH/continuous/logs"
tmux -L ru-feat new-session -d -s continuous \
  'umask 077; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 12 python -B -u continuous.py "$BATCH" --watch >>"$BATCH/continuous/logs/continuous.log" 2>&1'
```

**Behavior.** Start each deck with one count per symbol, update only
answered trials, carry history across same-task runs and keep tasks
separate. For each of the twelve letter/deck pairs in BonusTask.m, let p
be the posterior probability the first deck has a higher letter probability.
Average max(p,1-p) over questions to get model-expected accuracy A. Scores
below are in percentage points, not probabilities of earning the bonus.

- `evsi_pp`: before seeing feedback, compute 100 times the change in A
  for each possible draw and average using the deck's predictive probabilities.
  This is one-step expected value of sample information, not a plan over
  all remaining draws. It can be zero even when beliefs change.
- `change_pp`: signed change in model-expected accuracy after this draw.
  This is a change in confidence, not observed improvement.
- `shift_pp`: mean absolute change in the twelve probabilities. Compare
  separately with predictive surprise and the Dirichlet KL update.

For the 21-person behavioral set, compare held-out next-stay log losses
as above. Separately predict the current deck from all three alternatives
using the [sampling model](../pupil/sampling.py) and prospective EVSI.
Compare to controls plus entropy; positive gain means better held-out
prediction, not necessarily preference for higher EVSI. The history
sensitivity adds deck choices at lags 2-5 within run, exposure indicators
(10+ pooled) and within-run counts. Compare gains within participant
against the same calculation treating digits as nominal symbols, a
negative control without an actual digit bonus test. The points model
also includes expected points. Intervals are descriptive paired t
intervals, not corrected inference on independent validation data.

Compare chosen minus mean unchosen EVSI within person. In 999 replays,
keep every decision fixed, shuffle feedback within person, run and chosen
deck, and recompute the online predictions from scratch. This conditions
on eventual choices and observed symbol totals: a descriptive check for
sequence effects, not a valid randomization test of an adaptive policy.
The replay interval is the central 95% of simulated cohort means, not a
confidence interval. Check the batched marginal computation against the
full four-draw calculation for each observed decision.

**Imaging.** `continuous.py` polls every minute after a pass, stopping
after a final pass at FEAT cohort exit or 96 hours. Omit `--watch` for a
single pass. Check logs for failures; restart to retry failed items.
Each task requires a QC-passed job and audited first level. FILM requires
both checked runs. Confirm the interleaved scan order and align event,
trial and PE rows. Publish per-task predictors and scores atomically.

1. Feedback: use unsmoothed ROI trial estimates from Python LS-A or the
   whole-slab FEAT/FILM LS-A. Regress each voxel's coefficients on one
   within-run standardized predictor and an intercept using OLS. This is
   a second-stage slope, not a new FILM parametric GLM. Include amount
   and signed prediction error for points, the three comparison scores
   for letters, and surprise and KL for both. Feedback EVSI checks
   carryover of a pre-outcome variable, not the value of the seen letter.
2. Decision: fit the original ROI time series by OLS. Modulate choice-plus-confirmation
   decision boxcars with standardized chosen-deck EVSI or expected points.
   Keep pooled decisions, individual feedback regressors, misses and the
   audited nuisance design. No future feedback enters decision weights.
3. Report unadjusted and adjusted models. Adjust for linear/quadratic trial,
   RT, exposure and deck; for feedback also include feedback-window FD and
   symbol indicators except for points and prospective EVSI. Adjusted RPE
   varies only through expectation conditional on digit. Inspect the
   fraction of predictor variance remaining after partialling out controls
   (`retained_1/2`) before interpreting near-collinear estimates.
4. `scores.tsv` gives the within-person spatial Pearson r of the two slope
   maps in each of four study ROIs, not single-trial reliability. Constant
   or non-estimable targets remain undefined. `summary.tsv` takes a median
   across all four ROIs, then across people with complete maps. Compare
   methods on matched people, not unpaired cumulative medians. Do not
   select a model or exclusions by observed correlations.

## Visual run diagnostic

After both tasks have checked visual results, run
`python visual_diagnostic.py "$BATCH" "$SUB" "$BEHAVIOR" "$PRIVATE/new-diagnostic"`.
Requires converted series manifests and acquisition sidecars beside the
batch. Verify original choices and feedback times; compare between-scan
intervals from scanner acquisition vs MATLAB save timestamp minus logged
duration (whole-second precision, unknown save latency and clock offset).
This cannot establish absolute synchronization.

Compare fitted peaks across FILM, LS-A OLS and pooled OLS; the decision
coefficient uses a one-second equivalent for the choice-plus-confirmation regressor.
Inspect halves and leave-one-trial-out means of the original LS-A coefficients,
motion, DVARS, temporal SNR, nuisance variants and alternative decision
durations. The no-decision variant is deliberately misspecified. Compare
V1/V2 and the remaining common slab; adding its mean time series is a
sensitivity check, not a correction. Map similarity compares each run
to the other three pooled across tasks. Inspect joint choice/feedback
two-second interpolated response bins and joint onset offsets from -6
to +6 seconds. Periodic events can alias, so never retime or reject a
run by maximizing fit or by the sign of a coefficient.

## Manuscript checks

See the [scope and estimands](../../docs/reward-questions.md) before
interpreting any model. For the candidate archived FEAT designs and the
new participant-space analysis, respectively:

```bash
umask 077
export BATCH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python archived_design.py "$PROJECT" "$PRIVATE/new-archive-audit"
mkdir -p "$BATCH/regional/logs"
tmux -L ru-feat new-session -d -s regional \
  'umask 077; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; nice -n 12 python -B -u regional.py "$BATCH" --watch >>"$BATCH/regional/logs/regional.log" 2>&1'
```

The archive audit reads the two runs of points model 01 and both variants
of letters model 03. It checks the first four feedback contrasts, referenced
event durations, log commands, input naming and registration link names.
It neither runs the old scripts nor certifies the submitted model, actual
preprocessing history or atlas alignment. Review missing designs, never
replace them with a different model. The design calculation uses demeaned
first-level matrices, not the original higher-level Z maps.

The regional watcher polls once a minute after each pass until FEAT cohort
exit or 96 hours. Single pass: omit `--watch`. Inspect logs and retry
failed items by restarting on unchanged inputs. Use a fresh output tree
after changing any inputs. For each QC-cleared participant, require the
audited Python joint four-level fits for all four runs. Separately compare
the four checked FEAT/FILM LS-A runs, averaging single trials within level.
Only pair methods on the intersection of available subjects.

- `rsa.tsv`: each row is one participant, estimator and ROI. All entries
  use spatial Pearson correlations. Pooling averages level maps across runs
  before computing six distinct within-task pairs minus 16 between-task
  pairs. Independent comparisons use the 12 off-diagonal early-by-late
  within-task pairs minus the mean of both 16-cell between-task blocks
  (points early vs letters late, letters early vs points late). The mean
  scan lag is two in both cases; lag distributions differ. `*_across` gives
  the respective subtracted term. Matching advantage is mean diagonal
  minus mean off-diagonal within task. Diagonal trend correlates the four
  matching similarities with ranks 1 through 4. Differences are points
  minus letters. `interactions.tsv` compares those differences within person.
- `design.tsv`: condition counts and a design-only benchmark. For each run
  let W be the first four rows of the full design pseudoinverse. Under
  independent equal-variance white errors, the pooled coefficient error
  covariance is proportional to the sum of W W' across runs. Normalize to
  correlations and average the off-diagonal. This is not an empirical null,
  a correction to subtract from the data, or a model for FILM Z statistics.
- `amplitudes.tsv`: direct time-domain OLS feedback fits in each ROI, not
  the two-stage regression in `continuous.py`. Reconstruct each run from
  its joint-fit residuals plus its four fitted feedback terms. The omitted
  fitted nuisance component lies in the span of the same nuisance columns
  retained in every refit. Verify joint and LS-A projections against saved
  betas, propagating the float32 residual rounding bound through each fit.
  Include an unmodulated feedback regressor and one standardized modulator
  at a time. Adjusted fits also convolve the trial controls described above.
  Report the isolated one-second fitted peak in percent signal per within-run
  SD. Weight both runs equally; require two estimates per subject.
- Summary intervals are descriptive uncorrected 95% t intervals over people,
  not voxels, trials or matrix cells. Do not use repeated interim summaries
  for stopping, exclusions or confirmatory claims.

## Replay Figure 3 on archived FEAT outputs

Run the design audit above first. This analysis does **not** use the new
preprocessing, single-trial estimates, or their QC exclusions. In the
trialwise environment, add Nilearn 0.10.2; obtain the default 2 mm mask
from the nltools 0.5.1 wheel without installing its older dependency stack.
The mask SHA-256 should be
`3b3e7328fc14c5e31630f822b9a053f8164dd99b98cb339910a149e68ed12368`.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install -r requirements.txt nilearn==0.10.2
python -m pip download --only-binary=:all: --no-deps nltools==0.5.1 -d "$PRIVATE"
unzip -j "$PRIVATE"/nltools-0.5.1-*.whl nltools/resources/MNI152_T1_2mm_brain_mask.nii.gz -d "$PRIVATE"
python archive_bins.py "$PROJECT" "$PRIVATE/bincheck.tsv"
python archive_maps.py "$PROJECT" "$PRIVATE/MNI152_T1_2mm_brain_mask.nii.gz" "$PRIVATE/maps" --workers 4
python archive_rsa.py "$PRIVATE/maps" "$PRIVATE/replay" \
  --checkpoint "$PROJECT/Code/.ipynb_checkpoints/RSA_new-checkpoint.ipynb"
python plot_archive_rsa.py "$PRIVATE/replay"
```

- `bincheck.tsv`: match both informative models' design-referenced EVs to
  feedback onsets and the respective archived quartile tables. Separately
  compare levels with the programmed deck frequencies and the reconstructed
  historical subjective levels. Inspect the deck 3, K branch in the archived
  [objective code](../legacy_rsa/source/Obj_prob_inf.md). Do not silently
  fix labels in a replay; a corrected analysis requires different estimates.
- `maps.tsv` and private arrays: require the two corresponding first-level
  source names in each level-two design. Each person contributes three
  models x four levels x three Z maps (level two and both first levels).
  Record file hashes and affines. Reproduce the archived continuous ROI
  resampling via the background slab, then the default nltools brain grid
  with Nilearn's NiftiMasker and threshold >= 0.95. Sample Z maps separately
  with that masker. Header-based resampling does not register individual
  anatomy to a template. Keep zero-filled areas for the notebook replay;
  `common` additionally intersects all contributing FEAT masks resampled by
  nearest neighbor. Inspect voxel counts; intersection does not fix alignment.
- `participants.tsv`: use both informative variants, without combining them.
  `level2` uses the eight original Z maps. `pooled` averages the two level-one
  Z maps per level. Both use six distinct within-task pairs and sixteen
  across-task pairs. `separate` uses the same first-level inputs but the
  independent early/late comparisons described above. `all_pairs` changes
  only the across-task baseline to all four run combinations. The diagonal
  of the within-task cross-run block is excluded throughout. The estimand
  is task similarity, not decoding or same-level generalization.
- `act` / `ict` subtract the shared across-task mean from each within-task
  mean. `summary.tsv` uses paired participant contrasts including ACT minus
  ICT and pooled minus separate. Only the explicitly unpaired columns use
  independent-sample tests, for historical diagnosis. The archived test
  used the adjusted scores. `striatum.tsv` reconstructs the two-level
  dorsal/ventral by task repeated-measures tests as squared paired t values.
  Intervals and p-values are unadjusted; no inference treats map pairs as
  independent observations.
- The optional checkpoint argument validates all four historical task
  comparisons and the two saved vectors per ROI (ACT within and ICT minus
  across) against the non-`_subj` replay at absolute tolerance 1e-10. It reads
  the specific private checkpoint as data, never executes it. The public
  notebook does not contain those outputs. Keep all outputs private.

## Noise-only replay of Figure 3

Use the archived inputs, Nilearn version and mask above; the private
`maps` directory must be from the same unchanged archive. The two steps can
run sequentially or concurrently. In separate detached sessions, use the same
absolute paths, one BLAS / OpenMP thread per worker, and a fresh private
directory for each analysis. Example (after activating the environment):

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u archive_noise.py "$PROJECT" "$PRIVATE/maps" \
  "$PRIVATE/MNI152_T1_2mm_brain_mask.nii.gz" "$PRIVATE/noise" --workers 3
python -u simulate_rsa.py "$PRIVATE/noise" "$PRIVATE/maps" "$PRIVATE/null" \
  --seed 74921 --draws 2000 --workers 6 --wait-minutes 360
```

- Historical ACT 01 and non-subjective ICT 03, two runs each, not the
  reprocessed data. Read each design's BOLD input, logged scalar, VEST
  matrix and contrasts. Demean and refit all columns without whitening to
  reconstruct the missing residual series. Fix the noise scale to FEAT's
  saved voxel SD, standardize the four contrast rows, compare with the
  stored t statistics and check interpolated patterns against the historical
  Z maps. Keep the notebook ROIs including unsupported voxels for this
  diagnostic. See `audit.tsv` for reconstruction errors and design hashes.
- Draw an independent random phase per positive frequency, run and participant
  (real sign at Nyquist), shared across voxels. This preserves residual power
  spectra and spatial cross-spectra, including circular autocovariance.
  Apply the same design contrast rows, with no fitted signal added. Rotating
  those rows by the inverse phase is equivalent to rotating every voxel's
  residual time course first. Tests compare the two explicitly.
- Contrast pooled versus separate runs using identical fixed-scale first-level
  estimates for observed and simulated data. This is not a level-two FEAT
  simulation, re-estimation of each draw's variance, or a test of the new
  FILM estimates. No one is excluded by the new preprocessing gates here.
- Only publish a cohort summary when every participant is present. The
  first row along axis zero of each array is observed; subsequent rows are
  the draws. Other axes and seed are in `config.json`. `summary.tsv` gives
  empirical 2.5th and 97.5th percentiles of simulated cohort means and the
  percentile of the observation, **not** a confidence interval or calibrated
  p-value. The simulation assumes circular stationarity, breaks the timing of
  motion spikes and task-locked variance, and conditions on fitted residuals
  which can retain unmodeled signals. It can demonstrate a source of apparent
  similarity, not partition causes or establish absence of a neural effect.
- Interrupted work may resume on unchanged inputs and code only: completed
  participant files are reused. Do not run two copies writing the same stage.
  Check exit codes and error logs, not only the number of files.

## Informative levels and exploratory searchlights

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python information_levels.py "$PROJECT" "$PRIVATE/levels"
python -u searchlight.py "$BATCH" "$PRIVATE/search" --workers 3 --watch
```

The level audit uses the historical imaging cohort, both informative runs
in order, excluding missed feedback. It does not require any pupil data or
choose a label from the imaging results. `trials.tsv` contains chronological
model quantities, `counts.tsv` reports per-run counts and means for the
two binning schemes, and `correlations.tsv` summarizes within-run Spearman
correlations averaged over runs per person. Keep these targets distinct:

- `programmed`: frequency of the observed letter given the chosen deck
  (10-40%, checked against CardGameTask.m). The original EV table can
  disagree; use the reconstructed deck and letter, not that table.
- `legacy_level`: the historical subjective count bin. It incorporates
  within-run ranking and is not a prospective estimate of surprise.
- `surprise_bits`: negative log2 of the predictive probability before the
  draw. `update_bits` is a posterior-to-prior distribution divergence.
- `shift_pp`: unsigned mean change in the model's probabilities for the
  twelve bonus comparisons. `change_pp` is a signed change in modeled
  optimal-choice accuracy, not observed bonus performance. Do not
  interpret a large update as necessarily beneficial. See bonus model above.

Searchlights are computed separately by task as soon as two checked FEAT
runs and participant QC are available. Re-run with identical settings to
retry missing outputs; omit `--watch` for one pass. The watcher exits after
the FEAT cohort exit marker or 96 hours and reports failures. Use a fresh
directory after any model or data change.

- Use percent-signal trial PEs, unsmoothed, in participant T1 space. Centers
  must be fitted in both runs and retain at least half a 4 mm sphere in
  physical coordinates. No extrapolation beyond the acquisition. Subtract
  each trial's spatial mean inside the sphere. Fit voxel means and SDs on
  the training run only. Use fixed ridge regression (penalty = number of
  supported voxels), not within-run classification or tuning on test data.
- Predict points for ACT; for ICT, separately predict programmed frequency,
  surprise, bonus belief shift and the shift conditional on both frequency
  and surprise. Remove trial index, squared index, RT, deck, prior deck
  exposure and FD from the training target. ICT also adjusts for log(1 +
  exposure) and letter identity. For evaluation, partial out the held-out
  nuisance design from predictions and targets within that run. No test
  labels enter model fitting. Inspect both folds and `audit.json` for how
  much target variation survives adjustment. Low residual variation limits
  sensitivity. Points remain inseparable from numeral identity.
- `neighbors.nii.gz` counts supported voxels. The `*_test1_r`, `*_test2_r`
  and `*_mean_r` images contain signed held-out correlations and their
  arithmetic mean; untested centers are NaN. The target called
  `unique_shift_pp` is a conditional regression diagnostic, not proof of
  a unique neural process. These are exploratory individual maps. Do not
  select ROIs from peaks or interpret them as significant. Group inference
  requires separate alignment, a coverage rule, and multiple-testing
  control across locations and hypotheses.

## Cross-task transfer

Run in the private batch after the first-level audits. This uses the same
FEAT exit marker and Linux environment as the within-task searchlights.
Use a fresh output directory and log names. For a detached run, source
the environment in the tmux session, make the absolute paths available
there, and ensure the queue exit code is recorded even on failure:

```bash
umask 077
export BATCH
export TRANSFER="$BATCH/cross-task"
mkdir -p "$TRANSFER" "$BATCH/logs"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
tmux -L ru-feat new-session -d -s region-cross \
  'umask 077; python -B -u cross_task.py "$BATCH" "$TRANSFER" --workers 8 --watch >"$BATCH/logs/region-cross.log" 2>&1; echo "$?" >"$BATCH/logs/region-cross.exit"'
tmux -L ru-feat new-session -d -s region-sensitivity \
  'umask 077; python -B -u transfer_qc.py "$BATCH" "$TRANSFER" --until "$BATCH/logs/region-cross.exit" >"$BATCH/logs/region-sensitivity.log" 2>&1'
```

- **Question:** does a pattern trained on larger versus smaller point
  rewards generalize to more versus less predictable letters, or to
  larger versus smaller modeled belief shifts? Also train each ICT target
  and test on ACT points. Predictability is **higher** for more frequent
  letters, not for surprising letters. Neither points nor model updates
  are direct ratings of pleasure or observed learning.
- **Folds:** within participant, train on one source run and score each
  opposite-task run. Use all four train/test pairs in order (1,1), (1,2),
  (2,1), (2,2) per direction. Check the actual counterbalanced scan numbers
  and trial indices. Runs are disjoint within a fold but reused across
  folds and directions. Average the four scores per participant, not the
  trials or people across folds. Neither direction is an independent
  replication of the other.
- **Features:** require all four checked unsmoothed FILM runs. Intersect
  the fitted, positive-mean masks, use the same 4 mm searchlights and
  training-only scaling and ridge penalty as above. Also train separately
  on each entire eligible anatomical ROI, without peak selection. Check
  that the percent signal change values agree with the stored ROI arrays.
- **Primary exploratory score:** train on the continuous target with the
  same nuisance adjustment as within-task decoding. Evaluate held-out
  partial Pearson r. Check retained target variance in each run: trial
  position and exposure may explain much of the belief shift.
- **Secondary score:** train a separate ridge model on a centered binary
  label without adjusting labels for nuisance. High means 3-4 points,
  programmed probability 0.3-0.4, or shift strictly above the within-run
  behavioral median (ties low). Score the other task by ROC AUC with average
  ranks for ties. Chance is 0.5. This is not accuracy or an adjusted test;
  visual identity, trial time and exposure can contribute.
- **Files:** each `transfer/` contains `roi_folds.tsv`, `audit.json`,
  `neighbors.nii.gz`, four-volume `*_folds.nii.gz` maps and corresponding
  mean maps. At the root, `roi_subjects.tsv` and `roi_summary.tsv` give
  participant means, sample sizes and descriptive means and standard errors.
  Without `--watch`, run one pass. The watcher requires complete outputs at
  exit. Omit `--until` for a one-pass sensitivity summary after decoding.
- **Sensitivity:** `motion.tsv` records coverage group, task order and
  maximum run count of frames with FD > 0.5 mm. `sensitivity.tsv` compares
  all available participants per ROI, those eligible in every ROI, and
  those with no run exceeding 20% such frames (out of 326). This last
  check is exploratory, chosen after inspecting motion, not a change to
  eligibility. These summaries do not test for a difference between
  targets or establish group significance. Address dependence and
  multiplicity before inferential use.

## Transfer summaries and group searchlights

Use fresh private outputs. `TEMPLATE` is the existing TemplateFlow
`tpl-MNI152NLin2009cAsym` folder with the 2 mm T1w and brain mask. These
commands assume the within-task searchlight directory is
`$BATCH/regional/search1` and transfer maps are under `$BATCH/cross-task`.
Run after successful completion of both searchlight queues. To produce a
separate, explicitly incomplete snapshot, add `--interim` to the first two
commands. Never treat the snapshot and later cohort as independent samples.

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ventral_transfer.py "$BATCH" "$PRIVATE/ventral.tsv"
python group_searchlight.py "$BATCH" "$TEMPLATE" "$PRIVATE/group" --workers 8
python plot_searchlights.py "$TEMPLATE" "$PRIVATE/group"
```

- **Whole ROI:** independently apply the same decoder to the audited
  Python LS-A OLS fits. Compare with the actual FILM ROI folds, never
  substituting OLS for missing FILM fits. Summarize each direction and
  their within-person average, including the paired programmed-minus-shift
  difference. The columns `low` and `high` are unadjusted 95% participant
  t intervals. AUC reference is 0.5 for a target and 0 for a difference.
  Compare the complete cohort with lower-motion and all-regions subsets.
  An interim matched OLS row uses only participants with available FILM.
  These exploratory comparisons do not adjust for selecting a region or
  target after seeing results. The two targets differ in retained variance.
- **Alignment:** pull each subject's native T1w center values to the 2 mm
  MNI152NLin2009cAsym grid with the fMRIPrep T1w-to-template transform.
  Check brain-mask Dice > 0.90 as a gross registration check. Use nearest
  neighbors to preserve NaNs and avoid smoothing. Use at least 80% of each
  sample per location, within the template brain. This coverage gate
  concerns centers, independently of whole-ROI coverage. Map the original
  ventral ROI with the checked template bridge for display only.
- **Spatial inference:** use one mean per participant at each center;
  subtract 0.5 for AUC. Jointly flip the signs of each independent person's
  full set of maps, preserving missingness and dependence across locations,
  directions and targets. Use the maximum absolute one-sample t over all
  tested centers in all eight transfer and five within-task maps on each
  draw. Use 8,192 unique patterns (or exhaust the two-sided sign space if
  smaller), including the observed signs. This exploratory family-wise
  correction assumes joint sign symmetry under the null. It is not a
  trial-label permutation test. It is separate per sample and does not
  correct across interim looks, ROI tests or sensitivity analyses.
- **Outputs:** `available/` and, when different, `lower_motion/` contain
  count, signed effect, t and family-wise p images, the maximum statistic
  distribution, a summary table and a three-page figure. Colors show
  unthresholded effects. The spatial mean of small searchlights whose
  centers fall inside the ventral ROI is not a model fit to the whole ROI;
  those spheres can also include voxels outside the mask.

## Ventral transfer diagnostics

Use the existing first-level audits and the four checked FEAT runs per
participant. This watcher can start after the Python fits are complete.
It polls the FEAT queue every 30 seconds, independently of the searchlight
queue. Use a fresh private directory. Omit `--watch` for a snapshot.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u ventral_diagnostics.py "$BATCH" "$PRIVATE/ventral-diagnostics" --watch
```

- `runs.tsv`: fraction of each informative target's centered sum of squares
  retained after nuisance regression, plus raw, adjusted and binary target
  correlations. These are properties of the same behavioral rows for
  both estimators. The adjusted target is normalized before ridge fitting;
  a smaller retained fraction does not mechanically rescale Pearson r.
- `participants.tsv`: use the original ventral mask, trial order, training
  procedure and task order. `slope_r` is the spatial correlation across
  informative runs of voxel slopes for the continuous target.
  `binary_map_r` uses high-minus-low maps. `within_r` and `within_auc`
  train on one informative run and test on the other, averaging the two
  directions. Transfer scores average the four run pairs and both task
  directions within participant. Binary labels were never residualized.
- `summary.tsv`: separate OLS and FILM means for available and lower-motion
  participants. The difference is programmed predictability minus belief
  shift, paired by participant with unadjusted 95% t intervals. Check
  sample sizes while FEAT is running. A watch ending with missing FILM
  cases reports an error; it never fills in OLS scores for them.

Compare the standard continuous decoder with two informative-task changes,
keeping the points model fixed. First omit linear and quadratic trial
position and both exposure terms, retaining deck, letter, RT and motion.
This restores variation but can admit time effects. Second, separately
condition each target on the other in addition to the standard controls,
using the run-specific projector for training and held-out scoring.
These are sensitivity checks, not new eligibility criteria or independent
replications. Weak repeatability limits both targets; it is not evidence
that reliabilities are equal or that a neural process is absent.

## Manuscript figures

Use the completed release, not a queue snapshot. The audit is read-only
except for its private output. Supply the same archived maps and notebook
replay used above. Run the cohort audit and matched RSA on the data host.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$PRIVATE/inputs"
python manuscript_audit.py "$PROJECT" "$BEHAVIOR" "$BATCH" "$PRIVATE/nuisance.tsv"
python manuscript_rsa.py "$BATCH" "$MAPS" "$REPLAY" "$PRIVATE/inputs"
python manuscript_figures.py "$PRIVATE/inputs" "$REPLAY/participants.tsv" \
  "$BATCH/ventral-diagnostics/summary.tsv" "$PRIVATE/figures"
```

Alongside `matched_rsa.tsv`, the inputs directory needs `motion.tsv` and
`roi_subjects.tsv` from the final cross-task analysis, and the paired
behavioral summary from [task_contrast.py](../pupil/task_contrast.py)
named `task-contrast-paired.json`. This summary uses both games without
requiring any eye recordings. All figures, tables and inputs stay private.

- Audit: compare saved nuisance columns with the fMRIPrep tables and
  numeric VEST designs, after centering and the appropriate scaling.
  Inspect the actual FILM commands, trial counts, choice timing in the
  original logs, outliers and residual degrees of freedom. Historical EV
  files are the currently available copies, not guaranteed immutable inputs.
  The companion cohort table uses the union of archived imaging and
  behavioral IDs. An illustrative upper fence on equal-run mean FD uses
  complete four-run records only. Neither an unmatched ID nor a high FD
  flag establishes an exclusion reason. Do not infer registration from
  matching header geometry.
- Figures 1-2: show the counterbalanced design, programmed decks and
  paired task/choice checks. The imaging group is a subset. Forecast
  gain describes environmental structure, not learning or pleasure.
- Figure 3: keep archived fixed effects distinct from the matched comparison
  of pooled vs. separate first-level maps. Re-average checked FILM trial
  estimates using either reconstructed count ranks or the programmed
  frequencies used in decoding. Stop on empty cells or a mismatch with
  the archived independent-run or count-rank reference estimates.
- Figure 4: magnitude RSA correlates the four level indices with the four
  same-level cross-run similarities. This is neither a mean BOLD slope
  nor a test of transfer. The latter averages both train/test directions
  within person before contrasting predictability and modeled belief shift.
  S1 shows individual estimates, motion and adjustment sensitivities, and
  the separate binary classifier.
- `estimates.tsv` contains paired contrasts and unadjusted two-sided
  participant t intervals/tests. RSA differences are points minus letters;
  decoding differences are predictability minus shift. The regional
  interaction subtracts dorsal from ventral on matched participants.
  `holm_four` adjusts across four anatomical regions separately for each
  family, model, sample, direction and metric, not across all analyses.
  No folds, trials or voxels count as independent participants.

### Figure 4 and transfer sensitivity

Run after the archival replay and matched RSA above, with the same
Nilearn environment and nltools mask as the archived Figure 3 analysis.
No FEAT refits or new exclusions. Keep every output private.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python archive_magnitude.py "$PROJECT" "$MAPS" \
  "$PRIVATE/MNI152_T1_2mm_brain_mask.nii.gz" "$PRIVATE/extension"
python feedback_sensitivity.py "$BATCH" "$PRIVATE/inputs/matched_rsa.tsv" \
  "$PRIVATE/extension" --repeats 2000 --seed 271828
```

- `magnitude_summary.tsv`: use the same masks, first-level runs and four
  matching-level correlations as the archived magnitude notebook. Cross
  the saved Z images versus the first four coefficient images with both
  archived letter models. Verify unit contrasts and the first Z image
  from each run against the Figure 3 cache. Unpaired t values are for
  provenance only. Similar numbers cannot identify the submitted model.
- `balance_summary.tsv`: begin with the programmed-frequency FILM RSA,
  verifying the unmodified estimates. Within each participant and run
  ordinal, draw as many trials per level in both games as the smallest
  of the eight cells, without replacement within draws. Use identical
  indices across regions. Average the four-level trend across draws per
  person, then compute participant t intervals. Matching reduces precision;
  it is not a test of the cause of an attenuation. An all-trial alternative
  computes the mean spatial correlation across every cross-run trial pair
  at each matching level, then fits an equal-level linear slope (change in
  trial-pair r per level, not a correlation of correlations).
- `transfer_summary.tsv`: the original bidirectional partial-r analysis
  plus the chronological predictive probability for the observed letter
  (`p_prior`, before updating, with one prior count per deck and letter).
  This is an observer model, not a participant rating. Confirm the
  original programmed and shift scores in each direction. In a second
  specification, project out deck-by-letter indicators as well as the
  original controls in each letter run. This removes all static pair
  contrasts, including the schedule itself. Do not attempt to estimate
  a programmed-frequency effect in this specification.
- `design_summary.tsv`: mean residual target variance fractions relative
  to centered totals, residual dimensions and signed target correlations
  across letter runs. Low residual variation and anticorrelation limit
  interpretation. Leave-one-out ranges in the group summaries omit one
  person at a time, not one run. Holm adjustments are separate per metric,
  model, direction and sample across the four regions only. These analyses
  use the same data as the original comparisons and are exploratory.

### Point-pattern expression and subsequent choice

```bash
python feedback_choice.py "$BATCH" "$PRIVATE/extension"
```

Use the same point-target ridge model. For a point scan, train on the
other point scan. For each letter scan, score with both point models
separately, standardize each output within the test run, then average and
standardize again. No outcome of the subsequent choice enters training.
For each participant, task and region, predict repeating the deck on the
immediately following trial (no misses or run crossings) from that score.
Fit a linear probability model with run, linear and quadratic trial,
choice duration, linear and log exposure, previous repetition, FD and
deck-by-outcome indicators. Include past-based probability and belief
shift for letters. Report percentage points per within-run SD and the
paired points-minus-letters difference. This is an association with
held-out pattern expression, not out-of-sample prediction of behavior;
the choice regression uses both runs. Inspect constant-choice cases and
residual degrees of freedom before interpreting the summaries.

## Next choice and matched visual comparison

Use the completed release and original logs, not interim subsets. Run from this
directory in a private Linux environment as above. REVIEW is a new private
directory. The mixed models require R (tested with 4.6.0, lme4 2.1-0, Matrix
1.7-5); point R_LIBS_USER at an appropriate library. Retain the logs for
optimizer, singularity and version checks. The three analysis jobs can run
concurrently in tmux. The report reads only completed outputs.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export MPLBACKEND=Agg
mkdir -p "$REVIEW/checks"
python stay_events.py "$PROJECT" "$BEHAVIOR" "$REVIEW/events.tsv"
for group in behavior imaging; do
    for model in schedule rank adjusted order shape; do
        target="$REVIEW/checks/${group}_$model"
        Rscript --vanilla stay_glmm.R "$REVIEW/events.tsv" "$target" "$group" "$model" >"$target.log" 2>&1 &
    done
done
wait
python review_rsa.py "$BATCH" "$MAPS" "$REVIEW/rsa" --workers 6
python review_nuisance.py "$BATCH" "$REVIEW/nuisance" --workers 5
python review_summary.py "$REVIEW/rsa/participants.tsv" "$BATCH/cross-task/motion.tsv" \
    "$REVIEW/checks" "$REVIEW/report"
```

- The dependent variable is repeating a deck on the immediately following
  trial. No transitions across misses or runs. The schedule model uses
  four categorical levels (points and programmed letter frequency). The
  rank sensitivity uses retrospective count ranks for letters. These do
  not measure subjective probabilities. Both games were played by everyone;
  the imaging cohort is a subset, not an independent replication.
- Fit a binomial logit model by Laplace approximation with game by level
  and game-specific run and linear/quadratic position terms. Include random
  participant and participant-game intercepts plus independent linear
  slopes for point and letter level within participant. Inspect the logged
  fallback sequence and the final random terms. The shape sensitivity
  includes participant-game-level deviations; adjusted adds deck, previous
  repetition, latency, exposure and letter identity. Order tests moderation
  by starting game, not an independent effect of group.
- The omnibus likelihood ratio compares models differing by the three
  game-by-level coefficients (three-way interaction for order). High versus
  low conditional odds ratios use Wald intervals, with Holm adjustment
  across the three contrasts per fit. For order, use separate families for
  the order-averaged logit contrasts and moderation. Rates integrate over
  fitted random effects, average fitted probabilities within participant,
  then across participants. Order rates set the sequence covariate to zero.
  The participant profile check uses Hotelling's test on the three Helmert
  contrasts of raw differences in stay rates: equal participant weight,
  no covariates, approximate multivariate normality. Do not treat multiple
  specifications as independent tests or select one by significance.
- Re-extract unsmoothed percent-signal estimates from all four checked FILM
  runs. Use the four-run intersection with positive signal and residual
  variance in each region, including the saved visual V1/V2 mask. Verify
  anatomical membership against released grids and scalar contrasts against
  matched_rsa.tsv. The archived replay uses only original first-level Z maps
  and the original non-subjective bins, not the revised schedule. Pooled
  matrices average maps before correlation. Independent matrices compare
  the first run of each game (rows) with the second (columns). No absolute
  value, baseline subtraction, symmetrization or Fisher transform in the maps.
- Within each game, average distinct levels only, subtract the shared
  cross-game mean, then average the two scores or subtract letters from
  points. Compare each ROI with visual cortex only on matched participants.
  Holm families per model, coverage rule and estimator: eight paired
  visual comparisons (four regions by two scores); four anatomical tests
  per summary score; eight anatomical game-specific tests. Other rows are
  descriptive. Keep the existing 80% coverage rule, 50%, all measured and
  reduced-motion (80% coverage) checks separate. Missing tissue is not imputed.
- The nuisance check holds OLS, task regressors and the original released
  voxels constant. Verify baseline single-trial fits first. Compare adding
  derivatives and squares of motion and derivatives, or omitting motion
  outlier indicators alone. FD, nonsteady-state indicators, six combined
  aCompCor terms and cosine drift stay in all models. Report paired
  changes in RSA and bidirectional transfer (programmed minus belief shift);
  Holm across regions per metric and comparison. These are not FILM refits.
  Neither these checks nor the ROI sensitivities establish original exclusion
  reasons, or isolate the effect of adding a fieldmap.

### Paired FILM motion sensitivity

Start from a **completed** release with the retained masked input, masks,
mean volume, trial table and design for every FEAT run. Use the FSL
environment above and an absolute, private output directory on a volume
with room for a second set of fits. REFERENCE is the transfer.tsv from
feedback_sensitivity.py. The two commands can run in separate detached
sessions; start the scorer after the first status.json appears.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 12 python -B -u film_motion.py "$BATCH" "$REVIEW/film24" --workers 9
nice -n 12 python -B -u film_motion_transfer.py "$BATCH" "$REVIEW/film24" \
  "$REFERENCE" "$REVIEW/motion-transfer" --watch
```

The new fit adds first differences (zero at the start of each run),
squares and squared differences of the six rigid-body traces to the
existing design. These are the same 24 terms as the OLS check, not 24
extra terms. Verify that the original columns are numerically unchanged.
Preserve FD, motion spikes, cosines, nonsteady-state and aCompCor terms,
and fit the unsmoothed whole acquired slab with FILM. No preprocessing
or reclassification of participants. Workers launch four seconds apart
with the same memory and free-space admission checks as feat_queue.py.
Inspect status.json and individual logs. Never reuse incomplete fits;
stop and investigate failures before restarting the queue or watcher.

The watcher rechecks the original bidirectional partial correlations and
matches trials and ROI dimensions. Each new run must use the same FSL
version and lose exactly 18 residual degrees of freedom. Each participant
is scored after four checked runs. The final summary.tsv requires the
entire original sample. Read programmed_minus_shift with train=both
for the contrast of interest. Report both motion rules, uncertainty,
and the within-person change, not just which specification passes a
threshold. Holm adjustment is over the four regions within each metric,
model, direction and sample, not all variants. No automatic replacement
of the original model or analysis sample.

### Trialwise information and anterior coverage sensitivities

Use the same events.tsv from stay_events.py, both completed FILM runs per
game, the motion-transfer participant table and the programmed RSA table
from review_rsa.py. Keep evidence.py from the sibling pupil directory
available for its probability functions only; no eye measurements enter.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
python -B update_events.py "$PROJECT" "$REVIEW/events.tsv" "$REVIEW/update-choice"
for cohort in behavior imaging; do
  Rscript --vanilla update_glmm.R "$REVIEW/update-choice/transitions.tsv" "$cohort" \
    "$REVIEW/update-choice/$cohort.tsv" > "$REVIEW/update-choice/$cohort.log" 2>&1
done
python -B coverage_transfer.py "$BATCH" "$REVIEW/film24" \
  "$REVIEW/motion-transfer/participants.tsv" "$REVIEW/rsa2/participants.tsv" \
  "$REVIEW/coverage-transfer" --workers 4
```

Score each observed outcome before restricting to adjacent trials. Use
independent uniform Dirichlet priors on category probabilities per deck;
retain history across runs of the same game. Average the absolute change
in posterior superiority probability over three deck pairs and four
categories, in percentage points. Treat point amounts as category labels
for this matched control, not as additional bonus questions. The GLMM
tests game by within-person, within-game shift on next-choice repetition,
controlling for reward amount or programmed frequency, letter identity,
deck, exposure, preceding transition, latency, period and trial position.
The interaction is a ratio of odds ratios per one percentage point.
Check convergence and inspect the retained random effects in each log.
Repetition does not measure bonus accuracy or the utility of information.

Rebuild each participant's anatomical mask common to their own four runs.
Check both decoder directions against released scores at 80% coverage
and voxel counts against RSA. Compare 80%, 50% and all measured tissue;
do not change other regions' eligibility. Use paired regional differences
of the bidirectional predictability-minus-update contrast. A regional
difference is not established by comparing two significance decisions.

**Inference.** Following Rubin (2021, doi:10.1007/s11229-021-03276-4),
tie adjustment to the claim. Report individual estimates, two-sided p
values and pointwise intervals for distinct hypotheses. For an "any ROI"
claim use the four-region Holm column; for any regional difference use
holm_any_pair across all six pairs within the stated analysis. For a
conjunction require every specified component in its intended direction;
do not split alpha. Keep spatial correction for a search across locations.
Report all models and cutoffs as overlapping sensitivity analyses, not
independent replications or alternative routes to significance. Adjustment
within one specification does not cover selection across specifications.
These retrospective analyses are exploratory.

### Separate recovery extension

Keep the original cohort frozen. RECOVERY is a separate completed padded
batch with the two additional participants. Use absolute paths; EXT must
not exist. REVIEW is the directory two levels below BATCH holding
events.tsv, rsa2, motion-transfer and coverage-transfer from the checks
above. Use the same sourced FSL environment and Python as the earlier fits.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
export BATCH RECOVERY REVIEW EXT
nohup setsid nice -n 10 bash -c '
  python -u -B extension_film.py "$BATCH" "$RECOVERY" "$REVIEW/events.tsv" "$EXT" --workers 8
  rc=$?
  echo "$rc" > "$EXT-film.exit"
  exit "$rc"
' </dev/null > "$EXT-film.log" 2>&1 &
```

After both design audits have finished and the first fits start, launch
the second process from the same environment:

```bash
nohup setsid nice -n 10 bash -c '
  python -u -B extension_scores.py "$REVIEW" "$EXT" "$EXT-film.exit" "$EXT/paired"
  rc=$?
  echo "$rc" > "$EXT-scores.exit"
  exit "$rc"
' </dev/null > "$EXT-scores.log" 2>&1 &
```

Check both exit files for zero and inspect individual logs. Fit only
the additional runs; start the 24-term model after its matched baseline
passes. Reuse the original checked scores, not archived estimates for
the new participants. The scorer computes the original regional tests
first (original.tsv), then runs pooled and independent RSA on standard
FILM estimates, including V1/V2, and cross-task ROI transfer on both
motion models. It requires complete subject, model, region and direction
keys before producing regions.tsv and rsa_summary.tsv. Use sample=all
and cutoff=0 for all measured tissue; review the 50%, 80% and motion
screens alongside it. The regional contrast subtracts anterior from
ventral within participant before testing. No new searchlight inference.

### Affective-reward transfer pilot

The independent high/low guessing game provides affective reward:
gain/loss feedback does not change which guess is better on the next
trial. This is a separate question from choosing between games or
paying for information. No postscan files are required.

Use only the trusted historical single-trial archive containing Behavior,
MVPA/data, guessinggame and cardtask. Use the original and extension
batches above for checked events, task order, motion and ROI definitions.
The new output directory must not exist. Run with the same thread limits.

```bash
umask 077
python -B guessing_transfer.py "$ARCHIVE" "$BATCH" "$EXT" "$PRIVATE/guess" --workers 4
```

Restrict this pilot to the overlap with archived trial Z maps for all
three games. Check the overlap against the intended cohort. Confirm
common anatomical space before interpretation: matching grids alone
cannot verify registration. The code checks log labels and onsets for
guessing, run order and answered trial indices for both card tasks,
point amounts, file order for the card games and first/last source
volumes per run. Coverage here means finite, varying voxels across all
six runs, not modern acquisition or brain-mask coverage. Do not mix
these archived Z maps with new FILM estimates.

Train on one guessing run at a time, adjusting gain versus loss for
response side, response time and trial position. Omit neutral outcomes
and misses. Evaluate gain/loss AUC on the other run. Separately transfer
to points, unsigned belief change and programmed letter probability in
both runs of each card game using the existing partial-correlation
controls. Average folds within person and compare targets within person.
Report the spatially centered ridge model separately from the signed
ROI mean. Opposite training signs cancel in the mean model; report
opposed_signs alongside its scores and retain all participants.

Keep private.tsv on the analysis host. In group.tsv, gain_response and
response_* are unflipped partial correlations, not cross-run predictions.
holm_four covers four regions per metric and mode. associations.tsv asks
a different question: do people with larger mean gain responses have
larger card-game responses? Report the correlations and their paired
differences with percentile intervals (10,000 participant resamples)
and leave-one-out ranges. These are exploratory associations, not
out-of-sample predictions of individual differences.

### Padded guessing-game batch

Use the 19 complete guessing pairs in the 21-person main-task release.
This is a scan-based intersection, not necessarily the original 19 or
the archive pilot. Missing or short scans do not imply nonparticipation.
Do not substitute archived Z maps. Stage into an unused private directory
on the analysis host. Use the same fMRIPrep 26.0.0 container, validator,
FSL and environment as for the padded cohort, including FS_LICENSE,
TEMPLATEFLOW_HOME and FMRIPREP_IMAGE. Use absolute paths. ORIGINAL and
EXT are the two checked main batches, REVIEW contains the original
motion24 fits, BEHAVIOR contains the trusted guessing logs. Pick two
eligible sentinels, one per main batch. Run from this directory with the
adjacent fieldmap_pilot and shared evidence module available.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
export BIDS ORIGINAL EXT REVIEW GUESS FIRST SECOND
export SCRIPTS="$PWD" PY="$FSLDIR/bin/python"
"$PY" -B ../fieldmap_pilot/guess_batch.py "$BIDS" "$ORIGINAL" "$EXT" "$REVIEW" "$GUESS" --sentinels "$FIRST" "$SECOND" --stage-only
"$PY" -B guess_film.py "$GUESS" --behavior "$BEHAVIOR"
nohup setsid nice -n 8 bash -c '
  "$PY" -B -u "$SCRIPTS/../fieldmap_pilot/guess_batch.py" "$BIDS" "$ORIGINAL" "$EXT" "$REVIEW" "$GUESS" --sentinels "$FIRST" "$SECOND" --workers 3
  rc=$?
  echo "$rc" > "$GUESS/prep.exit"
  exit "$rc"
' </dev/null > "$GUESS/prep.log" 2>&1 &
nohup setsid nice -n 8 bash -c '
  "$PY" -B -u "$SCRIPTS/guess_queue.py" "$GUESS" "$GUESS/prep.exit" --workers 6
  rc=$?
  echo "$rc" > "$GUESS/score.exit"
  exit "$rc"
' </dev/null > "$GUESS/score.log" 2>&1 &
```

Only the two task-card runs enter each container. Stage the main anatomy
read-only, recompute the TE2-based field, verify the original inputs and
field, inspect both resampling reports, and check the 30-slice crop and
shared T1w functional grid. Release the remaining queue after the first
pair passes. If a sentinel *audit* needs repair, inspect both successful
container exits first. Only after the launcher has stopped, --recheck
re-audits the same two sentinels and releases untouched jobs. Use a new
exit marker and log for a restart. Never reuse an incomplete FEAT folder.

For 272 frames per run, estimate each answered feedback event including
neutral (0.75 s) with unsmoothed whole-slab LS-A and FILM. Model decisions
and misses separately. The decision duration includes the 0.5 s highlight
after the response; use actual button latency for transfer. Add 18 motion
terms to the standard six, retaining the other main-model nuisances.
Use each person's intersection of all six fitted masks for each ROI and
report partial coverage. Train and score as in the pilot, using percent
signal PE maps for all games and the original counterbalanced order.
Check jobs/*/status.json, film24/status.json and both exit codes. The
watcher publishes interim.tsv by participant and group.tsv and
associations.tsv only for complete paired scores. All outputs are private.

### Revision cohort and acquisition audit

Use this workflow for the revision. The older region-specific releases
and archive comparisons below are for provenance and method checks only.
Use a fresh private output directory and the same FSL, R library and
Python environment as the extension. BEHAVIOR and SECOND are the two
original MATLAB log directories. GUESS is the padded guessing batch.

```bash
umask 077
"$PY" -B task_audit.py "$BEHAVIOR" "$SECOND" "$ORIGINAL" "$EXT" "$GUESS"
"$PY" -B film_coverage.py "$REVIEW" "$ORIGINAL" "$GUESS" "$PRIVATE/coverage.tsv" --workers 4
"$PY" -B revision_cohort.py "$OUT" --main "$REVIEW" "$ORIGINAL" --workers 4
# Optional monitor for an uninterrupted guessing batch; stops on coverage holds.
"$PY" -B revision_cohort.py "$OUT" --guess "$GUESS" "$GUESS/score.exit"
```

The acquisition audit is an inventory, not an analysis sample. It checks
each file against its staged events. Window and outcome summaries are the
minimum, median and maximum of run medians. The second is estimated from
the next decision onset minus the current feedback onset and ITI. It is
not a display-offset measurement. Saved fields cannot verify a color or
shape that was never logged. Do not infer the acquisition script version
from matching trial counts.

Run the coverage audit after all fits exist. FEAT runs statistics only,
with BET off and an absolute FILM threshold of zero, not FEAT's
percentage-based preprocessing. Compare the registered field of view
(a constant native volume mapped to the T1w functional grid), fMRIPrep
mask, supplied positive-mean mask and positive residual variance at the
same anatomical voxels. Check both motion models on the main runs.
The four and six rows intersect runs within each person, never across
people. A boundary on the registered grid does not establish why the
slab moved or independently verify the registration.

For inference, require at least 50% common four-run coverage in **each**
of the four anatomical regions. Apply that retrospective decision once
per participant, including behavior, the visual control, RSA, mean
signal and decoding. The limit column in regions.tsv is zero because
selection has already occurred. Keep schedules and count ranks separate.
Standard and expanded RSA use the same people and matched ROI sizes.
The guessing check can start once participants.json is written. Use only
current 24-term fits for available pairs on this roster; report missing
acquisitions separately. Hold the release if six-run coverage needs
review. The monitor requires a successful upstream scoring exit. Do
not use its interim outputs as group results.

After reviewing a hold and verifying all eligible individual scores
exist, use a separate directory for a study-wide
sensitivity analysis. Recompute all pairs eligible under the main-task
screen from the checked 24-term maps and require agreement with every
individual score. Do not use an incomplete group table. Exclude any
participant failing the same four-region minimum on observed six-run
support from **every** outcome. A missing secondary acquisition is not
evidence of poor main-task coverage. Never select rosters by effect size.

```bash
"$PY" -B revision_cohort.py "$SENS" --main "$REVIEW" "$ORIGINAL" \
  --six-run-screen "$GUESS" --workers 4
```

For slope-map repeatability, supply the roster from the same analysis.
This recovers anterior masks missing from the original, more restrictive
cache using the checked whole-slab maps. Omit neither the roster nor the
coverage audit when reporting the revision. Use a new output directory.

```bash
"$PY" -B map_repeatability.py "$ORIGINAL" "$REVIEW" "$REPEAT" \
  --roster "$OUT/participants.json" --workers 4
```

### Matched feature pilot

Run in the trialwise environment with FSLDIR set. Use the revised
lower-motion main roster (ROSTER is the directory containing its
participants.json). The guessing analysis is separate: intersect that
roster with the complete guessing pairs. Both stages need fresh private
directories. Store source data, caches and individual outputs on the
private host. Export the absolute paths below and start from this directory.

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
export ORIGINAL REVIEW GUESS ROSTER CACHE OUTPUT LOG PY
nohup setsid nice -n 8 bash -c '
  "$PY" -B -u feature_inputs.py "$ORIGINAL" "$REVIEW" "$GUESS" "$ROSTER" "$CACHE" --workers 12 &&
  "$PY" -B -u feature_transfer.py "$CACHE" "$OUTPUT" --workers 12
  rc=$?
  echo "$rc" > "$LOG.exit"
  exit "$rc"
' </dev/null > "$LOG" 2>&1 &
```

Check the exit code before use. The staging step validates trial identity,
24-term FILM markers and grids, then extracts unsmoothed percent-signal
maps. Intersect physical support across the four main runs; for guessing
intersect all six, without making the secondary scans a main inclusion
criterion. Each feature set uses the same folds and outcomes:

- Train on one source run, test on both other-game runs, reversing the
  direction for main tasks. For guessing train only on gain versus loss;
  exclude neutral and missed trials. Score the other guessing run by AUC
  and both main tasks by partial r. Average within participant first.
- Baseline: two features, mean ventral and dorsal striatal activation.
  Parcel means use the FSL 2 mm Harvard-Oxford 25% maximum-probability
  atlases, split cortical labels at the midline, prefer named subcortical
  structures to cortex, and require 30 common voxels per parcel.
- Standardize voxels and fit PCA on training trials only. Fit ridge on
  the first ten component scores. All ridge models use the number of
  features as the penalty with training-only scaling.
- For a sparse voxel set, bisect training trials in time. For each
  adjusted target, keep the top 1% of voxels by the smaller absolute
  half-sample correlation, requiring matching signs. Fit ridge on these
  voxels. This is supervised within-run stability, not independent
  run-to-run reliability.
- Fit LASSO-PCR on all nondegenerate training PCs. Standardize each PC
  and fix alpha at half the training-only zero-solution threshold per
  target. Selection is sparse in components, not necessarily voxels.
  This adaptation of [Wager et al.](https://doi.org/10.1056/NEJMoa1204471)
  does not use their pain maps or establish a validated signature.

summary.tsv contains within-person scores and paired changes from baseline,
with exploratory pointwise intervals and tests. Inspect each target as
well as the difference. A larger contrast need not mean better decoding.
folds.tsv contains source-run estimates averaged over matching test runs.

held_summary.tsv compares a separate leave-one-person-out model on
parcels to the two means trained on the same other people. Pool trials
of the corresponding source run from those people only, retaining labels
present in at least 80% of training participants, imputing missing
features with training means and refitting PCA and LASSO. The test person
does not supply training examples. These folds share training participants;
their summary is descriptive, without independent-sample p values.

### Four-region and matched guessing analyses

Use the same host, absolute paths and environment. REVIEW must contain
the completed extension21/paired tables and the historical pilot under
extension21/guess-v3. Use fresh private directories for each output.

```bash
"$PY" -B reward_review.py "$REVIEW" "$PRIVATE/regions" --original "$ORIGINAL"
nohup setsid nice -n 8 "$PY" -B -u reward_review.py "$REVIEW" "$PRIVATE/paired" \
  --guess "$GUESS" "$GUESS/score.exit" </dev/null > "$PRIVATE/paired.log" 2>&1 &
```

regions.tsv compares all four anatomical regions, all six pairs and the
equal-weight striatum minus hippocampus contrast. Apply each minimum
coverage within person and region before forming differences. Keep the
two motion models separate. The cross-task transfer score contrasts
predictability and updating, not points versus letters. activation.tsv
instead relates spatially averaged percent-signal trial estimates to
targets within each run using the same partial-correlation controls.
Compare points minus updating within participant between the two
striatal regions. These retrospective tests are not preregistered.
trends.tsv reports the four regions by two games for each binning
scheme. The eight-test adjustment applies to a claim that any of those
trends is present, not to every inference in the study. Do not select
between binning schemes by significance.

For guessing, compare both pipelines on the same participant IDs per
region and mode. AUC is cross-run discrimination (chance .5), not an
ICC. Compare paired changes against zero. Pipeline changes include
preprocessing, grids, model and effect units. Do not attribute change
to one step. descriptive.tsv is interim QC only; comparison.tsv requires
all checked participants and a successful scoring exit. Report the
paired differences between targets, not a difference of significance.
Intervals and two-sided tests are pointwise. Define any joint claim
and its family separately before interpreting the results.

For spatial repeatability, run the following separately with the same
source archive as in the pilot and a fresh output directory:

```bash
nohup setsid nice -n 10 "$PY" -B -u map_repeatability.py "$ORIGINAL" "$REVIEW" "$PRIVATE/repeat" \
  --guess "$GUESS" "$ARCHIVE" "$GUESS/score.exit" </dev/null > "$PRIVATE/repeat.log" 2>&1 &
```

main.tsv contrasts standard and expanded motion terms on the released
four-run grids (the stricter original 80% screen, not the re-extracted
50% anterior sample). For each target, correlate the two run-specific
adjusted slope maps over voxels before averaging over participants.
The optional guessing monitor scores checked runs again without fitting
new GLMs. It checks the saved AUC and transfer estimates before comparing
gain/loss slope repeatability under the two pipelines. The new six-run
coverage threshold is 50%; archived coverage uses finite varying tissue.
descriptive.tsv is for monitoring only; matched.tsv requires successful
completion and all expected archive matches. The archive must be mounted.

### Spatial scale sensitivity

After staging the matched feature pilot, use the same environment, cache
and main roster. Supply a fresh private output directory. No guessing
game maps enter this analysis.

```bash
"$PY" -B spatial_pooling.py "$ORIGINAL" "$REVIEW" "$CACHE" "$ROSTER" "$SCALES" --workers 6
```

Keep the anatomical ROI, trial estimates, voxel weights, run pairs and
decoder penalty fixed. Separately in each of the four regions, replace
each voxel with the mean of its in-region neighbors in the same 2 or 3 mm
cube (including itself). Keep the original grid and also score the
within-cube deviations alone. Average scores over all eight combinations
of zero and half-cube offsets before computing participant contrasts.
An isolated voxel contributes zero to the deviation map. The projection
preserves trial means and does not mix tissue across ROI boundaries.

Use programmed letter probabilities and points for the independent-run
RSA. Correlate the equally weighted mean feedback pattern and the
between-task difference pattern across early/late runs separately.
For transfer, remove the regional mean per trial and use both directions,
both information targets and the same run-specific controls as in the
main analysis. Verify the unpooled means and confidence limits against
the expanded RSA and motion-24 transfer tables before saving. The
summary uses pointwise paired participant intervals and unadjusted tests.

This exploratory check measures sensitivity to spatial pooling of fitted
maps. Coarsening reduces effective feature count, even with fixed array
shape. It does not simulate a different acquisition, reproduce the older
study's processing, measure effective BOLD resolution or isolate the
effect of slice acceleration. Detail can include stable anatomical,
vascular and noise patterns as well as task effects.

### Locating postscan files

Use only trusted study directories, not whole home folders. The inventory
reads files without modifying them or extracting ZIPs. Write a new
private index outside the scanned trees:

```bash
python -B postscan_inventory.py "$BEHAVIOR" "$BACKUP" --output "$PRIVATE/inventory.tsv"
```

The scan covers files up to 2 MiB with a MATLAB header or .mat suffix,
plus small .mat members of ZIPs. It skips symlinks, resource forks and
nested archives. Inspect unparsed files separately. Use hashes to find
duplicate copies, not infer identities. Check participant and task order
against the scanner logs and internal creation times. Practice can write
the same twelve accuracy and difficulty values by name and shape as the
bonus game; a filename or schema match alone does not establish timing.
Validate the purchasing trial count and coding separately.
