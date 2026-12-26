# Regional and cross-game follow-up

See [PLAN.md](PLAN.md) for the decisions made before the new fits. All
analysis and simulation stages use restricted inputs. Do not commit outputs,
rosters, identifiers, masks, source paths or reports.

## Running the checks

Use the trialwise environment and include this directory, trialwise,
trialwise/cardgame, trialwise/pass2, fieldmap_pilot and pupil on PYTHONPATH.
Use one thread per BLAS process. Set the existing private environment:

- W: audited pass2 cache, groups.json, export/stay_margins.tsv and weak/
  residual replay arrays. Keep the original group order for replay checks.
- CARD: three-task release with eligible.json, betas.tsv and people/ caches.
- G: padded monetary-task batch containing film24/. H: rebuild root.
- BEHAV: restricted task-log root with archived EV files. Optional script and
  copy checks use the study's original relative backup layout.
- O: a fresh owner-only output directory with an empty export/ child.
  Set umask 077. Review outputs before taking aggregate tables off the host.

Independent stages, runnable in parallel from this directory:

```sh
python regional_slopes.py
python ordered_choice.py ordered
python ordered_choice.py choices
python identity.py
python injection.py
python money_audit.py
python money_timing.py
```

Run `python paired_checks.py` **after** regional_slopes.py. Its run,
covariate and visual comparisons are post hoc; its archive comparison
checks duplicate files, not an independent task. The reported timing is
inferred from trial intervals, not a direct measurement of the screen.
Use `python plot_followup.py /path/to/reviewed/export` for the figure.

## Interpretation

- Regional slopes are in percent-signal units per within-run SD. Historical
  support reproduces prior fits; four uses only the main runs; adjusted
  adds feedback covariates to four. Categorical means use programmed ICT
  levels, not expectedness bins. Projection onto the centered control space
  uses its nonzero singular vectors. VIF is relative to a whitened intercept;
  fraction is the proportion of target variance left in trial space.
- H4 positive means larger point levels correspond to rarer letters. Counts
  are matched within half over all eight cells for 128 draws. Compare late
  minus early, not separate significance decisions for each half.
- Choice high and low estimates pool adjacent eligible transitions within
  person. The equal variant first computes the difference in each run.
- Identity uses 5,000 independent within-run, within-deck label shuffles.
  The upper tail asks whether observed balanced accuracy exceeds that null.
- Injection reuses the archived GLS replay stream for striatum and checks
  each null and several nonzero draws. Spatial patterns are centered,
  orthogonal across games, fixed across repetitions and scaled by the
  participant/region residual level-map RMS. The sampled mean is the
  expected measured correlation contrast, not a latent effect. Intervals
  on detection rates are Wilson Monte Carlo intervals. A grid crossing
  is conditional on this scenario and is not an equivalence margin.
- Files outside export/ can contain participant information. In particular,
  never publish the intermediate participant tables, cached draws, script
  paths or individual predictions.

## Independent monetary localizer

Use [A3.md](A3.md) and a fresh private O with export/ as above. Set PRIOR
to the preceding follow-up output containing slopes.tsv and cells.tsv.
Run `python localizer.py` (17 single-thread workers). The two monetary
runs select the highest third of VS coefficients after position adjustment;
the four independent main runs provide the test slopes. The script verifies
the original monetary fits and A1 anatomical fits before exporting.

Run `python plot_localizer.py /path/to/reviewed/export` for the figure.
In comparison.tsv, gain means localized minus full anatomical VS; ar and
film are adjusted slopes, while level is the mean feedback coefficient for
the indicated task. In reliability.tsv, train1 means select on the first
monetary run, evaluate the gain on the second, and conversely for train2.
In random.tsv, subsets share the whole-VS whitening operator, so the
reported contrasts can differ slightly from the separately whitened
regional estimates. The subset distribution is not a spatial null test.

## Within-person striatal comparison

Use [Striatum.md](Striatum.md), a fresh private O with export/, PRIOR as
above, and MONEY set to the independent monetary localizer output. Run
`python striatum.py` (three workers) to reuse the frozen estimates. The
script checks the complete region-by-task-by-run grid, prior summaries
and the monetary comparison. In striatum.tsv use sample=main, method=ar,
run=both and contrast=interaction for the primary ACT minus ICT difference
of ventral minus dorsal slopes. The method=mean rows address a separate
question about feedback levels. The smaller CardGame sample is only a
reference. Render with `python plot_striatum.py /path/to/reviewed/export`.
