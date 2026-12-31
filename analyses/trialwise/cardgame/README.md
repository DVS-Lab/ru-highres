# Independent outcome reference

Run only against a **private, verified** trialwise cache and separate paired
guessing-task derivatives. The reference parameter is signed outcome, not a
graded monetary amount. Never publish the resulting directories or logs.

Use the trialwise requirements plus pydicom (3.x), R and lme4. Put this
directory, its parent, pass2, the fieldmap pilot and pupil helper directory on
PYTHONPATH. Set single-thread BLAS. Set these environment variables to private
absolute paths:

- W: pass2 folder containing groups, input hashes and per-person cache
- H: parent reconstruction; G: paired guessing batch with labels, jobs and film24
- N: prior coverage audit; T: high-resolution scanner export root
- BEHAV: matching task-specific behavioral root containing MATLAB logs and EVs
- O: **new** restricted output with empty people and export subdirectories
- RU_DICOM_PREFIX: scanner folder prefix before the participant number
- REFERENCE: private JSON file with census (scheduled, delivered, adjacent),
  positive (count above zero), and contrast (frozen reference mean)

Set umask 077. From this directory run the following scripts with Python,
in order, checking for errors at every step:

1. source_audit.py and audit_missing.py: inspect scanner demographics, series
   completeness and event clocks. Do not silently promote incomplete scans.
2. stage_card.py: verify main input hashes and replay the prior contrast,
   validate paired acquisitions and construct common support. Inspect the
   cropped anatomical/functional panel and coverage before moving on.
3. observer_card.py: verify prior-only update targets and adjacency.
4. decode_card.py: held-run checks and paired continuous transfer. The fixed
   outcome order makes the rotation check diagnostic, not a randomization test.
5. glm_card.py: estimate separate aggregate time-series models and create the
   behavioral input. The ROI AR(1) approximation is not voxelwise FILM.
6. Run `Rscript --vanilla /path/to/choice_card.R` **with O as working directory**
   and run held_choice.py with Python. The rank sensitivity is retrospective.
7. plots_card.py: inspect the private individual panels separately from the
   aggregate diagnostics.

Do not resume into a different cohort or mix outputs from different inputs.
Keep environment versions, file hashes and the analytic decision record with
the restricted results. Do not interpret a transfer contrast as selective
coding without inspecting both signs, source reliability and nuisance controls.

## One-run recovery

Use a fresh O and leave the paired batch immutable. SUB is the scanner-linked
BIDS label, MAIN the verified main-task job, B the released main ROI batch,
V its directory containing film24, PREV the paired analysis, and T2 the
second scanner tree. OLD points to the historical main-task results directory
beside Behavior. The scripts assume the high-resolution study layout.

1. Convert only the verified extra series with dcm2niix (anonymized sidecar,
   base name series, gzip) into O/convert. Record the command's actual return
   code in O/convert.exit. Check identifiers, grid, protocol, nominal TR,
   independent clocks and historical EV correspondence with recover_single.py.
   This path is specific to an uninterrupted overlong fifth acquisition with
   a later aborted restart; it is not a missing-volume repair.
2. Run the fieldmap pilot run.sh on O/jobs/SUB with the numeric label, same
   container, padding wrapper and template cache. Save its return code in
   O/prep.exit. Source FSL's fsl.sh. Run single_qc.py with the current versions
   of verify, padded_qc and guess_film on PYTHONPATH. Inspect the cropped
   overlays before release. Single-run validation is opt-in. Never treat two
   pieces of one scan as independent runs.
3. For MISSING_LABEL (numeric), compare_exports.py compares T2, T and dated
   SNAPSHOTS using instance numbers, UIDs and file hashes. search_copies.py
   scans only colon-separated STUDY_SEARCH_ROOTS. clock_audit.py compares the
   anchored MATLAB and DICOM clocks and quantifies gaps at original positions.
   timing_control.py checks partial visual fit under both clock conventions
   against alternative schedules, without selecting timing from brain effects.

Never use concatenated nonconsecutive frames as a regular series. A clock
match is evidence of identity, not proof of absolute trigger timing.

## Missing-frame sensitivity

Use a fresh O with src, jobs, raw and export directories. Keep PREV pointed
at the paired release; REC points to the single-run release with a verified
clock audit. GAPMAIN is the completed anatomical job for MISSING_LABEL;
ARCHIVE_FSL contains archived first-level folders. Put the current scripts
and fieldmap run.sh and verify.py in O/src, first on PYTHONPATH. Use the
same environment as single_qc.py, with capped numerical threads. Scripts
expect this acquisition protocol, not arbitrary scanner layouts.

1. Run gap_clock.py, gap_batches.py and gap_protocol.py (current and archive
   separately). Check the actual design clocks, including fitted FEAT
   metadata. Batch boundaries support a timing check, not absolute sync.
   Run gap_main.py after the clock table. It holds target labels and image
   data constant while changing the event sampling times.
2. Launch gap_stage.py 0, then 1 and 2 once both frame maps exist. Save
   actual return codes to target.exit, replay1.exit and replay2.exit in O.
   The two controls use the first and middle paired-roster entries. Have
   gap_queue.py wait for completion, verify padding, distortion correction
   and no slice interpolation, then fit and score spatial replays. Complete
   gap_estimate.py controls before the queue starts scoring. Run
   gap_compare.py controls and gap_injection.py as separate checks.
3. Use gap_support.py and review cropped overlays, original indices, clock
   assignment, motion, full-mask fractions, intact windows and raw replay
   errors. Repeat gap_estimate.py controls and spatial with --reml for
   residual-likelihood covariance estimation. Only after manual review,
   set REVIEWED_GAPS=yes for gap_summary.py. Run gap_order.py for paired
   source comparisons and gap_plot.py for the private aggregate diagnostic.

Spatial-only stacks are temporary inputs for geometric transforms. Do not
feed them to ordinary FEAT, slice interpolation, temporal filters or a
regular-sampling model. Only the rigid parameters are taken from their
confound tables. The fit reconstructs acquisition times, drift and nuisance
terms at retained observations. Its motion differences cannot see movement
inside a gap. No missing response or voxel is imputed. Complete-run deletion
after preprocessing can benefit from temporal interpolation before deletion;
the separate raw replays assess that limitation. Agreement on maps is not
evidence of stable decoder transfer. Always keep paired validation separate
from single-source or incomplete-run sensitivities.

## Comparing intact source runs

Point PREV at the paired release and GAP at the timing sensitivity release.
Use the original intact paired roster only, a fresh restricted O with an
export directory, and the same single-thread numerical environment. Run
source_order.py first to verify target folds, chronology and correspondence
to the earlier source-specific scores. Then run these with Python:

1. source_trials.py motion and source_trials.py time in parallel. Both
   regenerate the fixed-mask baseline from the source maps and verify
   component estimates against the earlier scores.
2. After motion, run source_trials.py isolate and motion_alignment.py for
   both-sided nuisance controls and lagged-motion sensitivity. After both
   trial jobs run source_diagnostics.py for paired quality, attenuation and
   within-run checks.
3. source_schedule.py, source_stability.py and source_stability.py --contrast
   can run independently after source_order.py. Retain successful outputs,
   then use source_plot.py for the private figure.

Changes are second minus first source, separately evaluated on the same
target acquisitions. The task difference subtracts updating from points.
Repeated splits are averaged within people, not additional observations.
Disjoint trials within a run share first-level estimation; they are not
independent acquisitions. Order assignments and circular rotations are
diagnostic references under exchangeability and stationarity assumptions,
not evidence of randomized timing, habituation or causal mechanisms.

## Main-task context checks

These analyses use the full screened main-task roster, irrespective of
CardGame availability. Use the same environment, a new private O with
an empty export folder, W for the main-task release, GAP for the timing
audit, and T2 and RU_DICOM_PREFIX for clock verification. Keep BLAS
single-threaded. Run with Python:

1. main_context.py reconstructs chronological order, both decoding
   directions and the four physical pairs. Check against the prior
   participant contrasts. In parallel, main_boundary.py targets refits the
   original folds from the maps and checks all components. The optional
   --resume flag reuses completed private fold tables in the same O only.
2. Run main_boundary.py switch and main_boundary.py allruns separately.
   Each matches early deletions to repeated later deletions of the same
   answered count per run. Behavioral histories are preserved; nuisance
   projections are recomputed. Only redraw controls with unidentified
   behavioral targets. main_spacing.py verifies scan gaps, inspects
   leave-one-trial support and omits each run and pair in turn.
3. After all jobs succeed, run main_leverage.py then plot_context.py.
   All estimates and logs stay private.

The contrast in each ROI is points/probability minus points/updating;
the regional contrast subtracts anterior hippocampus from ventral striatum.
Never treat the overlapping folds as independent participants. Alternation
does not distinguish task history from serial position, and the far pair
necessarily includes the first and last scans.

## Deck evidence and task order

Use the same restricted environment and a fresh O. Set CONTEXT to the
completed main-task context directory and DECK to the earlier deck-learning
release containing schedule_draws.npy and export/strategy.tsv. Keep the
pass2 helpers on PYTHONPATH. In this extension positive order differences
mean ICT first minus ACT first (the reverse of the earlier context tables).

1. Run `python learning_inputs.py evidence`, `python learning_inputs.py choice`
   and `python learning_inputs.py neural` in parallel. These retain the
   scheduled positions of misses, compare to previous replay/choice results
   and validate original fold alignment before rebuilding second-run labels.
2. After all three succeed, run `python learning_order.py describe` and
   `python learning_order.py links` in parallel. Evidence is improvement over
   uniform in estimating the three decks, not measured participant accuracy.
   Sampling is chosen minus alternative expected improvement in modeled
   comparison accuracy, centered on finite-deck replays of observed choices.
   The two lead indices use only the first informative run. Prediction errors
   use omitted participants. Inference does not treat trial pairs as people.
3. Follow-up diagnostics: run `python learning_pairs.py localize`,
   `python learning_pairs.py alternative` and `python learning_history.py`.
   The max statistic covers each indicated comparison set, not the full
   exploration. History replays change earlier letters, keeping later
   choices, maps and exposures fixed; this is not a no-signal null.
4. Run `python plot_learning.py /path/to/export` on the aggregate tables.
   Keep all results outside version control, including figure outputs.

## Final-pair mechanism diagnostics

Use the same private environment with a fresh O and empty export directory.
Set PREV to the deck-evidence release and CARD to the three-task release
containing betas.tsv. No participant-level inputs or intermediate scores
should leave the restricted analysis environment.

1. Run `python late_models.py surprise`, `python late_models.py habituation`
   and `python late_models.py valuation` in parallel. These verify both
   directions of the original physical pair estimates before reporting
   changes. Run `python late_behavior.py response` and
   `python late_behavior.py choices` independently.
2. Run `python late_surprise.py` after the surprise and habituation jobs.
   It rotates only the component of surprise orthogonal to both targets,
   holding its length and their correlations fixed. This is a geometric
   benchmark, not a randomized-trial null.
3. After step 1 run `python late_summary.py` and `python late_overlap.py`
   in parallel. After overlap run `python late_letters.py`. Compare prior
   observations of a letter across decks with those in its specific deck.
   The cumulative log count and modeled surprise are algebraically linked;
   do not interpret them as independent measures of a subjective state.
4. Run `python plot_late.py /path/to/export` on the aggregate tables.
   An order gap within ventral striatum in the final pair and a regional
   difference averaged over pairs are distinct estimands. The diagnostic
   labels are sensitivity analyses, not model selection or mediation.

## Programmed versus experienced letter frequency

Reuse the preceding environment, including the main task cache W, and set
BRIDGE to the paired release with export/meaning.tsv and DECK to the
deck-model release with export/models.tsv. Use a new private O with an
empty export/ directory and restrictive permissions. Keep the cardgame,
trialwise, pass2, fieldmap_pilot and pupil code on PYTHONPATH. Limit BLAS
to one thread per process.

1. Run `python probability_history.py` (6 workers) and
   `python probability_transfer.py` (7 workers) independently. The latter
   verifies the old marginal transfers and held-person scores and creates
   participant-level scores.tsv and ranks.tsv in O. Do not publish them.
2. After transfer completes run `python probability_ranks.py` (5 workers).
   This verifies unshifted counts and scores before comparing them with
   2,000 within-run point sequence rotations, shared across ROIs.
3. Run `python plot_probability.py /path/to/export` on reviewed aggregate
   tables. Keep the tables and plot outside the repository.

P is the full schedule fraction, not the hazard given remaining cards.
For each observed letter, c counts earlier occurrences in n prior draws
from that deck across both ICT runs. Q = (c+1)/(n+4); E = c/n (1/4 when
unseen). These are observer summaries, not reported participant beliefs.
Compare each to P within person, keeping the same ACT data and update
target U. The U term cancels in this direct comparison.

The exploratory rank check compares ACT-trained readout values at two
ICT trials from the same deck and run. Audit ties in Q or E among pairs
with distinct P, but exclude them from both agreement and conflict sets.
Tied predictions receive half credit. Pool pairs within person, then
weight people equally. Rank the VS minus AH readout itself; this is not
the difference of two regional concordance rates. Rotations diagnose
timing sensitivity, not random assignment or independent replication.

## Postscan behavior

Use the trialwise environment and the same import paths as main_context.py.
Run `python postscan.py --root "$HIGHRES" --roster "$W/groups.json" --folds
"$CONTEXT/ordered_folds.tsv" --reference "$TABLES/main_order.tsv" --bank
"$BANK" --output
"$NEW_PRIVATE_DIR"`. Supply the high-resolution folder containing both
`ExperimentFiles/Behavior` and `__fromScanner/ExperimentFiles`, not the
earlier study or practice task. Use a fresh restricted output directory.
Keep all data, including private.tsv and the aggregate tables, outside Git.

Match the screened cohort, verify physical order, original summary scores
and all eight directed folds, and average within person. The focal outcome
D compares probability minus update transfer in VS versus anterior
hippocampus. Test quiz accuracy and relative ACT minus ICT premium choice
jointly over order alone using within-order permutations. Positive WTP
means paying the higher price more often for ACT; it is not a bid.
Report pointwise HC3 intervals, exact omitted-person prediction errors,
and the change in the ICT-first minus ACT-first coefficient. Treat separate
components, individual slopes, direction and late-run checks as exploratory.

The quiz bank is a verified TSV of left_deck, right_deck and correct_deck.
Its rows define candidate items, not the realized order. As a post hoc
benchmark, sum majority-key counts within each ordered deck pair. This
is the best fixed lookup ignoring the letter, not a universal null model.

Split correlations use chronological quiz halves and the first vs last
half of each price condition. Random splits balance difficulty or price
condition within person. Their distribution describes split dependence,
not a confidence interval. Quiz correctness has no recoverable item order.
Additional feedback before and during testing limits claims about knowledge
at scan end. These postscan measures do not identify causal mediation.

## Held-person premium prediction

Run `premium_prediction.py` with the trialwise environment and these arguments:

```
--postscan "$PREVIOUS" --folds "$W/folds.tsv" --reference "$TRANSFER_TABLE" \
--behavior "$HIGHRES/__fromScanner/ExperimentFiles/BehavioralData" \
--output "$NEW_PRIVATE_DIR"
```

The previous private release contains groups.json and estimates/private.tsv.
Use the original participant folds and the aggregate pass-two transfer.tsv.
This is an exploratory reversal of the postscan model: predict relative
premium choice in a held-out person, with order in both OLS models.
Gain is one minus the ratio of prediction sums of squared errors. Positive
gain means smaller errors. Use the upper permutation tail for improvement
regardless of slope sign, shuffling people within order. No price bids or
individual item identities are inferred.

The fixed AH updating model was motivated by the same participants. Compare
it with feature selection repeated inside each training sample over the
previous 13 outcomes and with the maximum-gain null over that same set.
These sensitivity tests cannot supply independent confirmation. Transfer
T denotes P minus U; specificity compares order-adjusted correlations using
paired participant bootstrap within order. Conditional models add AH over
one feature at a time. Timing checks are post hoc: distinguish first vs
last 27 purchases per premium condition from absolute halves and linear
change in trial position. Preserve the private prediction file outside Git.

## Purchase dynamics

Run with the same environment, using the frozen premium prediction release:

```
python analyses/trialwise/cardgame/purchase_dynamics.py \
  --previous "$PREMIUM" \
  --behavior "$HIGHRES/__fromScanner/ExperimentFiles/BehavioralData" \
  --output "$NEW_PRIVATE_DIR"
```

The previous release supplies final/private.tsv and final/aggregate/timing.tsv.
Keep all outputs private. Use the mean of the two within-price-condition
slopes of information choice over normalized trial position. Positive means
movement toward information, not necessarily crossing 50%. Compare against
raw choices, absolute halves, quarters and each premium separately. Report
both strict switch events in the whole cohort and the exact conditional test
among initial points majorities, fixing switch counts by task order.

Use each ROI's frozen bidirectional updating transfer to predict change over
order alone. Permute participants within order, retaining ROI dependence.
Compare held-person squared error with the order-only model. Separately,
train in one order and test on the other against the training mean. Distinguish
the four-ROI maximum statistic for a single outcome from correction for the
broader exploratory search. These checks reuse previously inspected data.

## Learning and cross-study comparison

Use the trialwise environment with cardvalue, cardgame, pass2 and pupil on
the existing analysis import path. All inputs and outputs stay private.
Keep the two cohorts independent. Supply the original complete behavioral
archive (one folder per person), the screened high-resolution experiment,
and the previous postscan and purchase dynamics releases. Use the same
screened roster and frozen motion-expanded trial maps as the transfer analysis.
In a new restricted inputs directory, place evidence.tsv and choice.tsv
from the learning analysis and targets_folds.tsv from the context analysis.
To generate the remaining inputs and run from this script directory:

```
python surprise_bridge.py --cache "$W" --output "$INPUTS/surprise.tsv"
python choice_replay_link.py --cache "$W" --choice "$INPUTS/choice.tsv" --output "$INPUTS/replay.tsv"
python purchase_learning.py --earlier "$ORIGINAL" --highres "$HIGHRES" \
  --postscan "$POSTSCAN" --dynamics "$DYNAMICS" --inputs "$INPUTS" --output "$NEW"
```

Score only delivered feedback, using prior counts by deck, with one initial
count per possible letter. Do not substitute a zero for withheld feedback or
bridge a missed response. Preserve actual histories when matching transition
counts. The primary comparison uses standardized trial predictors and
participant-level contrasts. The earlier free choices are not priced offers.
Use the full letter by deck-pair grid for symmetric updating and the earlier
archived quiz bank as a sensitivity analysis, not as realized question order.

Compare AH slopes, residual variation and order-stratified correlations
separately. The bonus test follows purchases. The conditional schedule replay
holds choices fixed and refits the same held-person models; it is not a
randomized manipulation. Do not interpret an observer forecast as measured
knowledge or count correlated neural targets as independent replications.

## Surprise and adjacent choices

Using the same trialwise environment and import path, supply the two
behavioral roots and the directory with original.tsv and current.tsv
from the verified learning comparison. Run in this script directory:

```
python surprise_persistence.py --earlier "$ORIGINAL" --highres "$HIGHRES" \
  --verified "$VERIFIED" --draws 5000 --output "$NEW"
python persistence_plot.py "$NEW/aggregate"
```

Keep the entire release outside version control. The workflow checks every
previous raw and adjusted slope. An eligible choice follows a displayed
outcome in the same physical run without an intervening lapse. In the older
task, a stored but undisplayed letter is used only as a negative control.
Position refers to the current deck's location on the next screen, not
the participant's subsequent response. A stable transition in a shuffled
layout is not equivalent to an always-fixed layout.

Primary summaries give people equal weight. Secondary common-slope fits
partial out individual nuisance coefficients and jackknife by participant.
The decomposition of each slope retains its full denominator; the within
refit instead uses the remaining predictor variance. Outcome weights are
ratios of target to nominal deck probabilities and do not change history.
Replays retain real choices, timing and misses. Compare schedule families
on the first 36 trials of both runs, removing boundary transitions. Treat
replays and artificial omissions as measurement checks, not interventions
on choice. The exploratory contrasts are dependent and unadjusted.

## Prospective information and ICT deck selection

Use the same environment and behavioral roots as above. BRIDGE is the
private learning comparison release with verified/ and inputs/choice.tsv.
Use an absent output directory outside the repository.

```
python deck_value.py --earlier "$ORIGINAL" --highres "$HIGHRES" \
  --bridge "$BRIDGE" --draws 2000 --workers 5 --output "$NEW"
python deck_value_plot.py "$NEW/aggregate"
```

For every answered decision, compare the three decks before seeing the
response or its outcome. Learn only from previously displayed letters.
Score the expected gain in optimal quiz accuracy, the expected reduction
in entropy of quiz answers, and the expected information about the deck
probabilities themselves. Distinguish each from expected letter novelty,
predictive entropy and the least exposed option. The one-step observer
does not optimize long-term reward or assume that people know the schedules.

Top-choice summaries use unique winners and include a separate fractional
tie check. Test excess over held-person predictions and incremental log
scores with participant deletion refits. Conditional letter-schedule
replays retain choices and masks; fixed-design recovery separately tests
estimation of known utility weights. Neither simulates an adaptive agent.
Participant estimates, simulation output and all aggregate artifacts are private.

## Realized ICT uncertainty and neural readouts

Use the trialwise environment with this directory, cardvalue, pass2,
trialwise, fieldmap_pilot and pupil on the import path. Set single-thread
BLAS. Use the screened 19-person pass-two cache, the earlier directed
surprise transfer TSV, and a fresh restricted output directory.

```
python quiz_roi.py --cache "$W" --reference "$REFERENCE" --output "$NEW" --workers 12
python quiz_group.py "$NEW"
python quiz_replay.py --cache "$W" --estimates "$NEW" --draws 2000 --workers 10
python quiz_gradient.py --cache "$W" --estimates "$NEW"
python quiz_plot.py "$NEW/aggregate"
```

Q is mean binary entropy over the twelve quiz comparisons before minus
after a displayed ICT outcome. It is signed. E is the pre-draw expectation
of Q; S is letter surprise, U the mean absolute change in comparison
beliefs, P programmed probability and K the deck posterior KL. Verify all
existing directed S/U/P folds. Use independent runs for centered-pattern
prediction; keep mean ROI associations distinct. Core removes the other
two of Q/S/U, net includes P, and history also removes K, E, novelty and
recency. Test participant means and paired differences, not pooled folds.
The maximum sign-flip statistic is per readout and term across anatomical
ROIs; it does not account for searching across outcomes or models.

The conditional replay resamples finite letter lists and rebuilds the
observer and outcome controls, keeping choices and maps fixed. Undefined
standalone P correlations are omitted at whole-replay level, not by person.
The exploratory gradient uses the opposite sign to the AH-PH table row.
All outputs, including diagnostic figures and source digests, stay private.

### Hippocampal gradient and spatial sensitivity

Follow the same environment and privacy rules. Use the previous verified
quiz output as `$NEW` and a fresh restricted directory `$OUT`. Supply only
the postscan columns subject, ict_first (boolean) and quiz (fraction correct).
The three commands are independent and use process pools internally.

```
python hippocampal_history.py "$W" "$NEW" "$OUT/history"
python quiz_link.py "$NEW" "$QUIZ" "$OUT/behavior.tsv"
python pooling_control.py "$W" "$OUT/pooling"
```

The gradient is the difference of run-specific mean-response correlations
(PH minus AH), averaged across ICT runs. Remove S, U and P before adding
subsets of K, E, first deck-letter occurrence and same-pair recency, in
that bit order. Average each participant's marginal changes over all 24
entry orders. Negative values mean attenuation. In boundary.tsv, zero
denotes native, positive widths pool over the hippocampal union, and
negative widths mean native minus pooled. Only this boundary test mixes
voxels across regions.

Compare leave-one-person-out quiz errors against task order alone; shuffle
within order, not across people indiscriminately. Q_net is the focal
predictor. The other specifications evaluate sensitivity, not a search
for the best predictor. Positive gain means lower squared prediction error.

For spatial transfer, match the previous 3 mm **within**-region scores,
then reassign voxels to cells at random, preserving occupancies, alignment
across runs and the decoder. Replicate zero is local, the next 16 each
average eight randomized grids. The contrast T is probability minus
updating transfer. Compare participant averages, not grids or draws.
This measures sensitivity of fitted patterns, not a lower-resolution
acquisition. All analyses are exploratory, with pointwise tests.

### Striatal components of spatial sensitivity

Use the previous pooling pilot (directory with participants.tsv), the
pass-two cache and the matched random-pooling output above. Run in a
private location with single-thread BLAS; use fresh output directories.

```
python striatal_detail.py "$W" "$PILOT" "$OUT/pooling" "$OUT/detail" --workers 10
python striatal_figure.py "$OUT/detail/estimates.tsv" "$OUT/figure"
```

The analysis verifies the existing transfer, spatial-detail and matched
pooling tables before export. Native minus pooled compares two fitted
models; detail fits the model again to within-cube deviations. Neither
the predictions nor the resulting correlations are additive. For each
metric the regions are VS, DS, their paired difference and -VS-DS.
For U the last quantity compares oriented contributions (-VS versus DS)
to the negative regional change. It is not an equivalence test. U_net
removes programmed probability and U_strict also removes surprise.
ACT and ICT denote training game. In both directions pair indices always
give the ACT run first. Within-game prediction uses the other run.

All intervals and tests use participants. Grid shifts, run pairs and
training directions are dependent diagnostics. The max_two column only
compares the two component regions for one metric and comparison; it
does not adjust for selecting this follow-up from earlier spatial tests.
The figure shows native, 2 mm and 3 mm pooled scores plus paired changes
at both widths. Open symbols denote 3 mm, not the separate detail-only
fits. Reuse the existing aggregate estimates for figure-only updates;
the participant analysis need not run again. Keep exports outside Git.
