# EyeLink timing and pupil feasibility

This is an exploratory run-relative reconstruction for the two reward tasks.
A similar duration is not a synchronization pulse. Inspect the actual message,
button and input channels before choosing a clock model. Without a shared
marker the offset and drift are **not identifiable** from endpoints alone.
Do not use the output to estimate precise response latency.

## Reproduction

Run here with Python 3.12, the [trial analysis dependencies](../trialwise/requirements.txt)
and [EyeLinkIO](https://github.com/scott-huberty/eyelinkio) 0.3.0. Pin this version:
the decoder captures the raw millisecond column before the library replaces it
with a regular sample index. This uses a scoped internal hook in a single
process. Do not run it concurrently in threads. Respect the bundled EDF API
terms. The synthetic tests do not require the reader.

Set BEHAVIOR to the restricted directory of numeric subject folders containing
MATLAB and EDF runs, MODELS to the archived FSL cohort root, and BIDS to the
rebuilt dataset. Verify the cohort and event identities first with
[verify_events.py](../trialwise/verify_events.py). Use a new PRIVATE directory
outside Git. All files produced by these scripts are private.

```bash
umask 077
mkdir -p "$PRIVATE"
python extract.py "$BEHAVIOR" "$MODELS" "$PRIVATE/native"
python synchronize.py "$PRIVATE/native" "$BIDS" "$PRIVATE/aligned"
python validate.py "$PRIVATE/native" "$PRIVATE/aligned"
python report.py "$PRIVATE/aligned" "$PRIVATE/qc.png"
python -m pytest -q test_synchronize.py
```

1. Pair via participant, task and **original interleaved scan ordinal** in
   the MATLAB filename. Keep missing records explicit. Compare the logged
   decisions and feedback against reconstructed events to 1 ms. Only answered
   trials have feedback windows; retain the original trial number.
2. Use elapsed time since first EDF sample and MATLAB run start as candidate
   matching origins; do not stretch, peak-fit, or interpolate the recordings.
   Inspect inventory.json for message counts, trigger changes, sample gaps
   and last sample minus MATLAB duration. Compare early and late gaze checks.
3. Convert area to its square root; leave diameter unchanged. Both remain
   arbitrary units. Reject zero, negative, nonfinite and tracker blink samples,
   extending loss by 100 ms on either side. Use observed samples only.
4. Use [-0.5,0) s before feedback and [0.5,2.5) s after feedback. Require 70%
   of nominal samples in **each** window. The provisional run screen requires
   at least half the run valid, 20 usable trials, duration discrepancy at
   most 250 ms and no sample gap above 20 ms. These are feasibility choices,
   not validated cutoffs. Report sensitivity rather than tuning to an effect.
5. Inspect horizontal gaze vs chosen deck around the button response
   ([-0.20,0.25) s, at least 60% valid and 10 trials). Compare against the
   other run's log within task and person and inspect shifts. Report signed
   correlations too: an inverted direction warrants a calibration check.
   The control does not establish the absolute time of feedback. Check
   stability of pupil changes on jointly eligible trials at fixed offsets.
6. The figure shows descriptive run medians, not independent subjects.
   Check audit.tsv and the individual traces before using any trial. Join by
   participant, task (aff/inf), within-task run and original trial, requiring
   both run_screen and usable. Never align by compressed row number or pool
   raw diameters across runs. The per-trial delta is post minus baseline;
   the figure expresses change as a percentage of trial baseline.

For later modeling, review lost tracking, implausible values, gaze position,
luminance, blink proximity, carryover and outcome-dependent missingness.
Do not treat a feedback-locked pupil change as a direct measure of valence.

## Magnitude and behavior

Both tasks are **within person**. First task is counterbalanced across
people. An informative run numbered 1 within task may be scan 1 or 2.
Recover order from original logs, not participant number or surviving eye
files. The task contrast uses only people with usable data for both tasks,
paired by ID. Inspect both sequence strata and the complete four-run subset.
Unpaired records contribute to task-specific summaries only.

Use the same aligned and native folders as above. PROJECT is the restricted
archive containing EVfiles. Run from here after verifying the behavioral
cohort and deck identities as in the [trial workflow](../trialwise/README.md).

```bash
python responses.py "$BIDS" "$PRIVATE/aligned" "$PRIVATE/native" "$PROJECT" "$PRIVATE/feedback"
python figure.py "$PRIVATE/feedback"
python -m pytest -q
```

For the point task use the displayed reward. For the letter task measure
change in evidence about the 12 questions in
[BonusTask.m](../../psychtoolbox/BonusTask.m), one for each letter and
unordered pair of decks. For each question compute the probability that the
first deck has a higher rate of that letter than the second. This compares
two independent beta marginals under the trial workflow's Dirichlet observer.
Update the chosen deck after each observed letter. Score the trial as
100 times the mean absolute change across all 12 probabilities, in percentage
points. E.g., a change of 12 pp on one question and zero elsewhere would
score 1 pp. Use all earlier answered trials, including those without usable
pupil data. No answer key or future outcomes enter the score.

This measures **revision**, not improvement, surprise, pleasure or the
expected value of sampling a deck. It may decline with exposure. Compare
against a two-count prior, surprise and KL in separate models. As a task
check only, compare the observer's favored decks after each run with the
objective key (half credit for ties). This does not recover actual answers.
Separately add the score to the existing leave-one-person-out next-stay
model, evaluating both runs regardless of tracking quality. This is an
indirect behavioral check, not the bonus test.

Fit within-run OLS slopes of percentage pupil change on within-run standardized
magnitude, adjusting for baseline, trial, button latency from the task log
and letter identity where applicable. Average runs within person, then give
each person equal weight. Report descriptive t intervals, signs, leave-one-out
means, and a paired contrast on the overlapping subset only. Inspect tracking
retention across levels. Sensitivities include unscaled predictors, unadjusted
slopes, additive change divided by run median baseline, extra history terms
(deck, exposure, trial squared), post-feedback gaze, positive gaze correlation
only, and +/-100 ms shifts on jointly usable trials. The latter use rounded
BIDS onsets. These are exploratory checks; lack of a reliable slope does not
establish equivalence or affective neutrality.

## Behavioral validation

```bash
python postscan.py "$BEHAVIOR" "$PROJECT" "$PRIVATE/aligned" "$PRIVATE/postscan.json"
python sampling.py "$PROJECT" "$BEHAVIOR" "$PRIVATE/sampling.json"
```

Use one verified copy of the original behavioral archive. Inventory numeric
folders, not practice subfolders. Report overlap with each cohort before
attempting any validation. For complete pairs check the bonus answer and
difficulty vectors, the purchasing condition balance and the premium flag.
The bonus files lack randomized item IDs. The purchasing task records chosen
price and whether it was higher, not both offers or the chosen deck.
Under the archived scoring convention condition 1 indexes paying extra for
points, condition 2 for information. Do not infer a dollar valuation, link
to individual bonus questions, or pool excluded cases into the study.

The separate sampling check uses both tasks for each behavioral participant
without requiring eye or postscan records. Verify deck, feedback, timing and
alternation against original files. Before each decision, average the
possible absolute evidence changes for each deck under its predictive
outcome distribution. The analogous score over the four point outcomes is
a within-person comparison, not a claim that points answer bonus questions.
Update only after feedback; carry beliefs across runs within task and clear
immediate repetition at misses and run boundaries.

Fit separate three-deck conditional logistic models with fixed unit L2
penalty. Center across alternatives, scale with training data and hold out
the same person in each task. Controls include deck, immediate repetition,
exposure (linear, log and reciprocal posterior total), and predicted points
for the point task. Compare with adding predictive entropy, then expected
evidence change. Positive increment means lower held-out mean log loss
relative to entropy plus controls. Compare increments **within person**
(letters minus points), also by first task. Fold training sets overlap;
participant summaries are descriptive, not independent-fold tests.
Sampling behavior cannot substitute for observed bonus performance.

## Paired task contrast

```bash
python task_contrast.py "$PROJECT" "$BEHAVIOR" "$PRIVATE/task-contrast.json"
```

This check does not use eye data or require tracking exclusions. Retain
both tasks for everyone, with an overlapping imaging subset as a sensitivity
check. Report task differences within person, including by first task.

1. **Available structure.** Freeze the one-count-per-category estimates
   from the first run of each task. Score outcomes given the chosen decks
   in the second run using mean negative log base two probability. Compare
   the actual mapping to the mean over all six deck assignments (including
   the actual one), and separately to a pooled forecast ignoring deck.
   Positive gain means lower loss using the true mapping. This checks
   information available in the sampled sequences, not participant learning.
2. **Subsequent behavior.** Fit participant-by-task linear probability
   slopes of next-trial deck repetition on within-person/task standardized
   points or realized evidence shift. Score beliefs on all answered trials
   before selecting adjacent decisions within a run. Both tasks adjust for
   run, linear and quadratic trial, prior exposure, archived response time,
   repetition of the previous answered deck and deck identity. Also report
   unadjusted, letter-identity and nonlinear exposure sensitivities.
   Positive slopes mean more repetition in percentage points per SD.
   Contrasts are letters minus points. These are exploratory associations
   between different predictors, not a shared subjective value scale or
   a test of emotional experience. Intervals are unadjusted participant
   t intervals, not confirmatory inference after model exploration.

## Joint pilot

Require the completed [single-trial pilot](../trialwise/README.md) for the
same participant, including qc.json, and four screened runs. BETAS must
point to that pilot's output. Use a new output folder.

```bash
python combined.py "$BIDS/$SUB" "$PRIVATE/aligned" "$BETAS" "$PRIVATE/joint"
```

Verify all answered event identities and timings before filtering. Preserve
the original beta row index. For each task, ROI and held-out run, compare
pupil prediction from controls alone versus adding either the ROI mean or
the spatially centered pattern. Use the pilot's ridge prediction procedure
and fit nuisance regressions on the other run only. Controls: magnitude,
trial, trial squared, latency, motion, exposure, deck, run-median-normalized
pupil baseline and letter identity for the letter task. This offline
normalization uses the run's own baselines. Positive delta_mse means lower
held-out error. Inspect both directions, trial counts, mask coverage and
motion before interpretation. Reverse folds are not prospective forecasts.
Neither direction establishes a causal relationship.
