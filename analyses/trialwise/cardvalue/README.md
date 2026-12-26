# Three-outcome monetary reference and behavioral intake

This directory extends the trialwise workflow. Do not put any restricted
inputs, outputs, release paths, rosters, plots or study notes in Git.
The original gain-loss implementation remains unchanged.

## Restricted stages

Use the trialwise requirements and private environment from
[followup](../followup/README.md) and [cardgame](../cardgame/README.md).
Include this directory, followup, cardgame, pass2, trialwise, fieldmap_pilot
and pupil on PYTHONPATH. Set O to a new private directory containing an
empty export directory. W, CARD, G, H, BEHAV, PRIOR and MONEY refer to
the corresponding read-only cache, source, study, log and follow-up roots.
GAP and REC are the audited irregular and single-window recovery releases;
LEARN is the earlier deck replay release. Use one BLAS thread per process.
The compact release check expects each script's actual status in O under
its basename with suffix .exit. Example from this directory in Bash:

```bash
umask 077
stage() {
    local status=0
    test ! -e "$O/$1.exit" || return 1
    python -B -u "$1.py" > "$O/$1.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "$O/$1.exit"
    return "$status"
}
```

Run `stage check_value` before other stages. Check successful exits before
advancing. Independent stages: value_profile, design_support, legacy,
choice_audit, value_location. After design_support run value_recovery.
After the gates run value_score and then value_summary. The remaining
stages value_verify, value_available and value_plot require the preceding
outputs. Run value_release last. Inspect the restricted tables and failure
counts before allowing only reviewed aggregates to leave the host. Keep
the participant steps plot and all source rows on the host.

- The original signed, unweighted decoder is an executable reference.
  The new models condition on eligible source outcomes before centering
  or scaling. Each training run assigns half its weight to each binary
  class; non-neutral outcomes share positive weight equally for the
  unsigned contrast. Standardized feature ridge penalty is feature count.
  Fold AUC averages the two non-neutral comparisons. Equal weights do
  not imply independent contrasts or validate an arousal interpretation.
- Use two-run transfer with one row per person for primary comparisons.
  Preserve the sign, report controls and both task components. Keep the
  available-source estimator sensitivities separate from held-run checks.
  Clock rotations are diagnostics, not randomized assignment. A nominal
  association with an unstable reference does not identify a mechanism.
- Design recovery simulates only target scores. Raw SD and residual SD
  calibrations address different questions. Do not treat conditional
  detection rates as a general power calculation or as observed data.
- The fixed sphere is intersected with available ventral-mask voxels.
  It is an approximate location check, not re-estimation of an old cluster.

## New-person extension

Use the same locked inputs and set FSLDIR to the checked FSL installation.
Run `stage loso_inputs` with the gap and recovery modules available, then
`stage loso`, `stage loso_scalar` and `stage loso_svm`. Run `stage loso_plot`
after these. The scalar check adjusts the unlabeled held monetary run for
guess, latency and linear and quadratic scheduled position before scoring.
The first stage samples existing FILM maps and applies the archived
adjacent-AR operator to additional monetary sites. It checks archived
native overlaps and records extra input manifests under O/aligned.
Do not reuse a partial cache without verifying its inputs.

- Fixed FSL 2 mm sites: bilateral Harvard-Oxford maxprob 25% caudate,
  putamen, accumbens and hippocampus; also test separate structures,
  original subdivisions and visual reference. Use the closest native
  voxel center after transformation within 2.5 mm. Atlas sites can
  share a sample. No spatial smoothing, supervised registration, or
  empirical feature selection. Zero after spatial demeaning represents
  unavailable sites; use a separate scalar model for regional averages.
- Fit weighted adjusted contrast templates excluding the test person,
  then rank monetary outcomes and evaluate frozen transfer. Template
  spatial vectors have unit norm per run; average runs within person
  then people. For the intact-source alternative only the training bank
  changes. The task-identity control can use stimulus and run differences.
  Same-position block exclusion is a sensitivity, not random assignment.
- A separate fixed linear LIBSVM sensitivity compares held-person and
  held-run performance with matched features. Both versions center runs;
  the adjusted version projects out guess, latency and scheduled linear
  and quadratic position from the entire monetary run, without labels.
  Balance outcomes within runs, runs within people and people equally.
  Divide each kernel by the training-only mean diagonal so the penalty
  is comparable across ROI sizes. Abort on nonconvergence. Predict with training
  support vectors only. Paired comparisons restrict evaluation to intact
  participants and keep other training donors fixed in deletion refits.
- Intervals and approximate two-sided tests use full participant deletion
  and retraining, not independent folds. Secondary comparisons are
  exploratory. Do not infer specialization from separate significance
  tests, nor reward selectivity from scalar contrasts with identical signs.

### Expectedness comparison

After the above stages, leave O pointing to the frozen transfer release.
Set STR to the previous striatal comparison root, PRIOR to the regional
release, and REVIEW to a new private directory with an empty export
subdirectory. Run `python striatal_expectedness.py`. Both tasks and runs
must be complete in both anatomical regions. Compare mean trial signal
directly, then check scalar orientations from monetary training. Use log2
pre-feedback probability (negative surprise), not updating. The interaction
is the ACT minus ICT difference in ventral minus dorsal coupling.
The change row subtracts the earlier updating-based contrast, preserving
within-person dependence. Direct estimates use paired t intervals and
sign flips; trained estimates use full deletion refits. Slope estimates
are separate from partial correlations.

### Deck history and letter repetition

Reuse O, PRIOR, W, CARD and REVIEW (the completed expectedness check).
Use a fresh owner-only HIST with an empty export directory. Include the
earlier cardgame and pass2 modules on PYTHONPATH. The following modes are
independent; limit BLAS to one thread per worker:

```bash
for mode in correlations native prediction replay sensitivity shared; do
    python -B striatal_history.py "$mode"
done
```

History uses prior delivered letters only. E is log2 of the add-one deck
forecast, P log2 programmed frequency, p raw frequency, F log2 of one plus
prior letter count over all decks, C the same count in the chosen deck,
L the log forecast reset each run. R includes first presentation in the
run and log scheduled lag for a letter. Never interpret E and C as
separate learning mechanisms after conditioning on deck exposure.

Report VS, DS and paired VS minus DS. Compare conditional associations
directly. Native models preserve the previous time-series and trial-map
controls. Prediction uses run-conditioned unit-length residuals and
reports proportional error reduction over zero, including prediction of
the regional difference itself. First and second refer to the test run.
Shared models hold out both runs of each participant and refit on each
participant deletion. Replaying earlier finite lists conditions on fixed
choices and later brain signals; it is not a randomization test of learning.

## Behavior-only intake

Run `python behavior_intake.py --dry-run` with no private files. For a
verified earlier study use `--intake PRIVATE_INPUT --output NEW_PRIVATE_OUTPUT`.
The adapter expects coded, tab-separated tables. Never use names or dates.
Do not pool studies. Reconstruct the older bins from original materials
separately; this code does not assume which cut points were used.

- events.tsv: study, person, task (ACT/ICT), scan (physical order), run
  (within game), trial, side, deck (1-3), rt, state (shown, omission, miss),
  display (actual shown symbol, blank otherwise), legacy_level (blank if
  unknown). Preserve draw and omission flags in additional columns. A miss
  has no deck; a scheduled omission after choice has a deck. The common
  prior counts only delivered displays. Optional programmed is the design
  probability for that outcome. Confirm the verified deck labels first.
- Optional totals.tsv: person and correct count. Totals alone support
  accuracy only. Without quiz answers, keep behavioral estimates separate
  from human knowledge.
- Optional answers.tsv: person, left, right, letter, answer and correct
  (both deck indices). Full item grid required per person. With item data
  require preference.tsv: person, resolved (ACT, ICT or verified none),
  deck, display. Do not code an unknown resolution as none. An ICT reveal
  before quiz updates only the pre-quiz history.
- Report within-deck linear probability slopes on adjacent answered trials.
  Quiz models predict left choices with oriented item effects, held-person
  training-only standardization, fixed logistic penalty, paired log loss,
  exposure and item-matched donor histories. Intervals delete a person
  and refit the held-out pipeline. Inspect mistakes conditional on whether
  history favors the objectively weaker deck. These are model comparisons,
  not causal estimates. No scan files are needed.
