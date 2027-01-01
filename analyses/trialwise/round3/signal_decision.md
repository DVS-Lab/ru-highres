# Signal quality and agreement between feedback maps

This exploratory sensitivity check was specified after the original products
were inspected. It asks how agreement between runs changes after removing
linear spatial associations with signal quality. It cannot identify the neural
or non-neural source of any agreement.

- Use the same screened 19 participants, four runs, 24-motion-term FILM fits
  and common voxel support as the original products. Retain the four anatomical
  regions and the separately reported visual comparison. Average the trial
  coefficients on their original percent signal scale over all feedback
  trials of each run. Center each map across voxels of its region.
- Within each participant, region and run, compute the spatial regression
  separately. Use that run's voxelwise temporal mean of the preprocessed
  unsmoothed input, its reciprocal, and temporal signal-to-noise ratio
  (mean divided by temporal population SD over all 326 volumes, equivalently
  100 divided by SD of the cached percent signal series). Include an intercept.
  Center and scale the predictors for numerical stability. Use ordinary
  least squares with the standard numerical rank cutoff and retain residuals.
  Do not pool runs to estimate nuisance terms or use fitted residual timeseries
  to define temporal signal-to-noise ratio.
- Use the original noise covariance and voxel counts unchanged for both sets
  of maps. Compare the first and second runs of each game and average the two
  cross-game products using opposite halves. Apply the original product
  kernel with 50% shrinkage toward the diagonal as primary, plus diagonal
  and unwhitened weights. Verify the unadjusted products against the frozen
  estimates before interpreting the control. Stop on support, input or
  reproduction failures without dropping observations or tuning.
- Report both sets of participant means, pointwise two-sided 95% Student
  intervals and two-sided one-sample tests against zero. Adjust by Holm
  across the four anatomical regions separately for each product, weighting
  and adjustment status. Keep the visual comparison outside these families.
  Show all estimates regardless of direction. Describe any attenuation
  without a threshold, a separate test of change or a proportion shared.
  Do not infer equivalence, identical representations or a causal mechanism.
  Keep all products and diagnostics private. Export only group summaries.
