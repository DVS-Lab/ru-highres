# Feedback geometry and transfer checks

Use Python 3.11+ and the parent workflow's dependencies. These are analysis
entry points, not a new package. Run from this directory with the parent
trialwise and fieldmap_pilot directories on PYTHONPATH. Use single-threaded
BLAS under multiprocessing. Keep every output and log outside the worktree.

## Portable experiments

Only numpy, scipy and pandas are required. Supply a fresh, existing output
directory. No subject measurements are read.

```bash
python geometry.py "$OUT/portable.tsv" --draws 2000 --workers 4
python frequency.py "$OUT" --workers 4
```

For a smoke test use 100 draws in geometry.py. The grid includes independent
noise, task-blocked versus mixed schedules, changes of event spacing, trial
counts and correlated run variation. frequency.py compares equal and unequal
counts at fixed total exposure. The two-type benchmark is qualitative, not
an exact reproduction of a published simulation. Its stimulus types occur
in one run. Compare direct within-type differences to within minus between.
In the four-level experiment, each task has two runs. A run is not a level.
Reported coverage refers to noiseless truth when defined. Null rejection
rates depend on which contrast is actually zero; do not confuse game
separation with consistency or different significance with an interaction.

## Restricted workflows

In a fresh private work directory W create export/. Set H (rebuild root),
B (base release), E (extension), V (reviewer fits), A (archive replay),
N (comparison releases), F (feature inputs), and LEGACY (read-only original
project) externally. The restricted programs use the naming and manifests
of the parent workflow. Require the host's FSLDIR, R libraries and referenced
dependencies. See the external execution manifest for the authorized release.
Do not reuse a work directory after changing code, inputs or membership.
Check exit status and validate caches before resuming within one run.

1. prepare.py --pilot, then prepare.py checks run order, trial identities,
   both design matrices and ROI support and caches PSC maps and fixed designs.
2. rsa.py replays historical and expanded estimates. transfer.py verifies
   paired folds, scale differences and projections. controls.py additionally
   requires counter.py and reward.py for provenance.
3. reward.py --pilot, then reward.py reuses FILM residuals for crossvalidated
   shrinkage distances, independent continuous prediction and mean responses.
   Compare uncentered and region-mean-centered maps. Six-term sensitivities
   use the same noise metric. No distances are clipped at zero.
4. recovery.py, consistency.py, diagonal.py, precision.py and counter.py
   check signal recovery, correlation attenuation, diagonal reliability,
   matched precision and counterfactual event coding. counter.py regenerates
   design columns with feat_model only in private scratch directories.
5. axis.py --pilot, axis.py and axis.py --weak follow transfer.py. The
   generative checks condition on observed behavior and impose spatial
   directions; they cannot discover or identify latent representations.
6. Run Rscript --vanilla behavior.R for the saved mixed models, and audit.py
   after transfer.py to generate aggregate checks and host-only digests.

The primary statistical unit is a participant. Never export participant
caches, trial rows, fitted objects, manifests, paths or rosters. Review the
aggregate allowlist and the run-specific decisions before release.

## Transfer stability follow-up

Keep W read-only after the primary run, including its weak-signal simulations.
Create a separate empty OUT directory with an export subdirectory, and set
OUT in the environment. Use the same imports, capped threads and private
permissions. Run bridge.py first, then stationarity.py and meaning.py. Never
export the participant rows at the root of OUT. The aggregate tables belong
in a private release's tables subdirectory. Run bridge_figure.py with that
release directory as its one argument.

The bridge aligns reverse folds by physical run, checks saved component
scores and counts joint detection events in cached simulations. The timing
check compares slopes using the same spatial metric within and across games;
it does not assume a bound on ridge predictions. The candidate comparisons
hold one game's target fixed. Within deck-letter cells programmed probability
is constant, so the residual signed axis and negative shift are identical.
These are retrospective checks, not independent tests of a selected axis.

## Deck experience follow-up

Reuse the frozen W and a new private OUT with export/. PREV points to
the completed stability follow-up. Use the same imports and environment
as above, with the current pass2 scripts first on PYTHONPATH. With
single-threaded BLAS run deck_learning.py, deck_models.py and deck_timing.py
independently. Each uses up to six workers. Run deck_strategy.py after
learning and deck_replay.py after strategy (up to 18 workers on Linux).
Run deck_ict.py before deck_reference.py. Validate exit codes before
using outputs. Only reviewed aggregate tables go into the private release.
Run deck_figure.py RELEASE to render from RELEASE/tables.

The observer only sees earlier outcomes. Its forecast skill and ideal
comparison accuracy are not participant reports. The replay conditions on
the recorded choice sequence, regenerates finite shuffled decks and refits
the observer and choice models. It tests an outcome-independent sampling
account, not optimal play. Changing training direction is not a direct
estimate of temporal change; use the fixed external-task reference as a
separate sensitivity. Do not equate shared-run timing with learning.
