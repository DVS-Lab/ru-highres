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
