# What the two card games can establish

This comparison concerns [Smith, Rigney & Delgado, 2016](https://doi.org/10.1038/srep20093)
(including the seven-page Supplementary Information) and
[Shen et al., preprint v1](https://doi.org/10.1101/2024.09.20.614186).
It is a rationale for reanalysis, not a retrospective registration.

## The unresolved question

Smith et al. (pp. 3-8, Figs. 2-4) found overlapping sensitivity to feedback
magnitude in right nucleus accumbens and a greater response to points in a
left ventral striatal cluster. The informative accumbens response correlated
with later bonus performance. That association is not itself a direct
comparison of two dependent correlations. The two regional PPI analyses
did not distinguish the games. A striatal ICA network showed differential
coupling with ventrolateral prefrontal cortex; this was neither a test of
local representational geometry nor evidence for directed influence.

The Discussion (p. 8) specifically leaves open whether finer striatal
patterns distinguish reward properties. That is the rationale for the
current MRI study. The extension to hippocampus asks whether feedback
representations differ by structure, not just whether another region
responds. Regional amplitude is a useful comparison, not the main advance.
The partial slab is not a whole-brain replication of the connectivity study.

## What changed

| Feature | 2016 article and supplement | Later task and preprint |
|---|---|---|
| Goals | Points for access; learn deck-letter relations for later performance | Same instructional distinction. Verify actual payoff contingencies independently. |
| Design | Two interleaved runs per game, 36 trials/run. Three outcomes; deck-dependent frequencies in both games. | Two interleaved runs per game, 40 scheduled choices/run in code. Four outcomes. Same distribution of points across decks, different letter distributions across decks. |
| Baseline | Scheduled no feedback on one third of trials. Included in imaging, excluded from persistence analysis. | Answered trials receive feedback. Misses are not randomized omissions. |
| Outcome metric | Points and surprise based on prior deck-specific counts (supplement pp. 1-2). | Points and ranked deck-letter occurrence counts. More common is not more surprising. |
| Transfer | Nine pairwise bonus questions; separate preference choices, ratings and exploratory skin conductance. | Twelve questions in BonusTask.m; DualExchangeTask.m is a different purchasing procedure. Do not import the earlier validation into this sample. |
| Measurement | 3 mm isotropic EPI; 4 mm smoothing; magnitude GLM and connectivity. | Finer partial-slab sampling; local pattern similarity in four anatomical ROIs. Spatial sampling is not effective resolution. |

The change to equal point distributions removes a stable advantage to
learning which deck yields the most points. It does not remove reinforcement,
attention, or subjective beliefs. Points index amount, not measured pleasure.
A letter can be rewarding. Successful acquisition of information means
using deck-letter knowledge on the bonus test, not necessarily repeating
or switching decks. Stimulus category, goal, memory demand, deck composition
and run context remain linked. Neither task classification nor a task
difference alone identifies a pure affective or informative code.

## Two tests at feedback

1. **Does task-related geometry generalize?** Reconstruct the within-minus-
   across comparison in Fig. 3, then compare patterns from distinct runs
   throughout. A common run contribution can correlate different levels of
   one game when maps are pooled. Benchmark estimation covariance using
   the design alone. Ask separately whether the same level repeats more
   reliably than different levels. Use within-person contrasts and direct
   task-by-region differences for anatomical dissociation.
2. **Does level predict pattern stability?** Fig. 1D and section 3.3 concern
   the trend over the four matched cross-run cells. This is not an increase
   in mean BOLD, a full distance model, or evidence that a letter improved
   the next choice. Report the individual cells, trial counts and precision.
   Contrast the historical bins with a prospective outcome model and
   check time, sampling history and symbol identity. An effect in one
   region and a null elsewhere do not establish anatomical specificity.

Keep the original analysis, the independent-run check and any new models
separate. The [local diagrams](prereg/) show letter identities in H1-H3
and an early/late cross-task probability-by-points contrast in H4. These
are not interchangeable with subjective bins or the Fig. 1D diagonal.
Verify the [dated registration](https://aspredicted.org/~N47uU5Qjkt),
amendments and submitted analysis code before assigning confirmatory status.

## Connecting the studies

The supplement defines surprise as minus log2 of the chosen deck's prior
predictive probability. A common outcome can still refine a belief. An
unexpected outcome need not change which of two decks is preferred.
Report separately:

- surprise on the observed draw, extending the earlier three-symbol
  observer to four symbols with one initial count each;
- the observed change in deck-comparison beliefs, and whether the better
  answer changes;
- expected improvement **before** drawing a card, a decision quantity,
  and actual postscan accuracy, a separate behavioral outcome.

The earlier NAcc plot (Fig. 2B) includes the no-feedback category. A
positive four-level slope does not establish a positive slope among
delivered outcomes. A direct bridge requires re-estimating the earlier
data with a separate feedback-presence term and a within-feedback slope.
In the present study estimate the latter only. Apply the same forward
choice alignment in both: feedback at t predicts choice at t+1, within a
run and without stepping over misses. Do not infer an error in the older
behavioral code from the later notebooks.

## Reporting boundaries

- Reconcile run lengths, bonus count, visual displays, nominal voxel
  dimensions, selected GLMs, actual preprocessing and ROI transformations
  against the acquisition logs and model files, not one text description.
- Compare archived Z images with coefficient estimates explicitly. Do not
  assign an atlas label to a native-space image by resampling alone.
- Use people as the unit of inference. Freeze the ROI families, directional
  contrasts, exclusion and multiplicity rules before final reporting.
  Distinguish corrections and robustness analyses from new exploratory tests.
- No eye measures or eye-based screening are part of this analysis. Do not
  substitute model-derived confidence for a missing behavioral endpoint.

See [analysis commands and definitions](../analyses/trialwise/README.md#manuscript-checks)
and [archival provenance](../analyses/legacy_rsa/README.md).
