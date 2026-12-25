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
