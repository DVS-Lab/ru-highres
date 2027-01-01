# Choice position in visual cortex

This retrospective positive control tests whether the position of a selected
deck can be decoded in another run. The principal comparison is across games,
where deck colors change but response positions do not. It cannot distinguish
vision, gaze or movement, or establish sensitivity to reward in another region.

- Use only the screened 19, both runs of each game and the original common
  unsmoothed V1/V2 voxels. Check the run, trial, event and deck order against
  the audited task records before decoding. Decks 1, 2 and 3 correspond to
  left, middle and right. Misses are never choices.
- Fit all answered choices simultaneously, separately per run. Model the
  selected frame with a 750 ms boxcar starting at display onset plus recorded
  response time, an approximation to the frame onset. Use the existing
  integrated double-gamma response and acquisition offset. Keep each feedback
  event as a separate nuisance regressor, along with the original pooled
  decision term, misses, intercept and scan nuisance terms including 24 motion
  terms. Use the existing feasible generalized least squares procedure with a
  common AR(1) coefficient within V1/V2, estimated per run. No deck labels
  enter the first-level model.
- Remove each choice map's spatial mean. Use the visual identity decoder
  with three categories. Standardize voxels on the training run only.
  Use centered one-hot training targets and linear ridge with penalty equal
  to the voxel count, predicting the category with the largest fitted score.
  Fit no alternative model. Reuse the label-independent prediction operator.
- Use every ordered pair of different runs, grouped into within-game and
  across-game comparisons. Require all three choices in both runs of a pair.
  Report lost pairs or contributors. Average the three held-out recalls
  (chance one third), then eligible pairs within each participant, then
  participants equally. Report both means with pointwise 95% participant t
  intervals. Do not treat folds or trials as independent participants.
- Independently permute choices within each run 5,000 times, preserving
  counts and reusing each run's permutation wherever it appears. Use a
  generator seeded by 261231, screened roster index and run index, zero
  based, point runs first. Compute the group upper-tail probability as
  (1 + number of null means at least as high as observed) / 5,001.
  Apply Holm correction across the two probabilities. Require an observed
  mean above chance and an adjusted probability below .05 for success.
  Report both tests regardless of direction. If neither succeeds, stop
  for review of alignment, timing and label order before finalization.
