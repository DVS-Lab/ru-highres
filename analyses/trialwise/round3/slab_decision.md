# Exploratory slab maps · decision before the group analysis

Use the screened main-task cohort (19) and, for the monetary contrast, its
subset with two intact monetary runs (17). Keep all six comparisons, including
null maps. Use the existing unsmoothed 24-motion-term FILM feedback estimates
scaled by 100 over each voxel's run mean. Fit no new event models.

- Average answered trials within each run, then the two runs equally, for
  points and letters separately. Subtract letters from points within person.
- For the two slopes use the existing adjusted trial-map estimator. Regress
  coefficients within each run on standardized point amount or log2 pre-draw
  letter forecast, adjusting for linear and quadratic trial, response time,
  log of one plus prior deck exposure, deck and, for letters, identity.
  Average slopes equally over the two runs.
- In each monetary run regress trial coefficients on indicators for loss,
  neutral and gain and centered linear and quadratic trial position. Subtract
  loss from gain and average the two contrasts equally.
  These voxelwise estimates complement the separate regional time-series fits.

Within each participant require fitted mask, positive mean and positive
residual variance in all four main runs, or both monetary runs for the
monetary map. Use existing anatomical registration to MNI152NLin2009cAsym
at 2 mm, nearest-neighbor support and support-normalized linear interpolation
of effects. Require template brain and complete participant coverage separately
for the five main maps and the monetary map. Apply a 5 mm FWHM Gaussian to
each participant's aligned effects, normalized within the corresponding
common mask. No extrapolation beyond the mask.

For each map use a one-sample t statistic. Assume independent participants
and symmetric errors. Use 5,000 sign patterns including identity, sampled
without replacement up to global sign using the group searchlight sign
generator with seed 81236. Compute TFCE separately for each sign with
26-neighbor connectivity, extent exponent 0.5, height exponent 2 and exact
integration between observed heights. The reference maximum spans both signs
and all voxels in that map's mask. Count ties as exceedances and retain
familywise p ≤ .05 per map. No joint correction across the six contrasts.

Report one peak per same-sign 26-connected component of surviving voxels.
Choose highest TFCE, then highest absolute t, then smallest MNI x, y, z
in that order. Give coordinates, signed t, estimate, corrected p and extent.
Retain an explicit row for any empty map. Extents are descriptive. Show the
masks and corrected effects on the standard anatomy. Do not select regions
or add tests from these maps.
