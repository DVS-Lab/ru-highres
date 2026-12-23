# GRE fieldmap processing

Single-participant pilots and cohort processing for the Rutgers partial-slab
reward data. This is separate from the OpenNeuro benchmark. Keep all inputs,
derivatives, participant labels, manifests, logs, figures and work directories
outside Git and in restricted storage. See [Padded cohort](#padded-cohort)
for the guarded parallel workflow.

## Input contract

Use the private BIDS reconstruction: one T1w, two numbered affective runs, two
numbered informative runs and their events. The pair in
`sourcedata/$SUB/fmap/` must contain the actual Siemens `_phasediff` image
(TE1 5.19 ms; TE2 7.65 ms), and a matching `_magnitude2` at TE2. Check the
DICOM components, phase convention, echo metadata, geometry, same-session
series provenance and intended task targets **before** staging. This code
rejects unfamiliar scaling or timing. It is not a general Siemens converter.

[BIDS case 1](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#case-1-phase-difference-map-and-at-least-one-magnitude-image)
requires magnitude1 at the shorter echo. Do not rename TE2 as TE1.
[FSL's guidance](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fugue.html)
allows either magnitude for masking and registration. We use a tight BET mask
with a one-step erosion and the scanner phase difference, not a single-echo
phase image. Preserve stored 12-bit codes rather than treating the centered
NIfTI values as radians. FSL unwraps phase with a 2.46 ms echo difference.
Convert rad/s to Hz by dividing by 2 pi.

The result is a **derived processing input** using the fieldmap/magnitude
interface, not a scanner-produced direct field map or archival BIDS release.
Only the task images are linked via B0FieldSource and BIDS URI IntendedFor.
The BIDS validator checks the adapter structure, not the scientific validity
of its contents. Never replace the raw data with this adapter.

## Execution

Run here with a private, empty absolute workspace and a reviewed `SUB`
label including the sub- prefix. Set `BIDS`, `PILOT`, `FSLDIR`,
`FMRIPREP_IMAGE`, `FS_LICENSE` and `TEMPLATEFLOW_HOME` to absolute paths.
Use a populated, private TemplateFlow cache. The launcher expects the Deno
BIDS validator (3.0.1) on PATH, jq and Apptainer. The pilot used FSL 6.0.7.17
and [fMRIPrep 26.0.0](https://github.com/nipreps/fmriprep/releases/tag/26.0.0).
The host uses Python 3.12, numpy 1.26.4, nibabel 5.3.2, scipy 1.15.2, matplotlib
3.8.4 and SimpleITK 2.4.0.

```bash
umask 077
mkdir -p "$PILOT"
python stage.py "$BIDS" "$SUB" "$PILOT/pilot"
cat "$PILOT/pilot/estimate.json"
# Check tight mask, unwrap, field sign, scaling and coverage before continuing.
bash run.sh "$PILOT" "${SUB#sub-}"
```

The launcher requests 16 CPUs, 8 OpenMP threads, 40 GB memory, no recon-all,
functional native and T1w outputs only. It refuses an existing run. Keep the
work directory for checking whether the field was actually applied. Check
the fMRIPrep HTML report, run summaries, registrations and confounds.
Do not compare participants as if they were paired correction conditions.

For synthetic tests of phase handling, link targets and fail-closed behavior:
`python -m pytest -q test_stage.py`. These tests stub FSL, not its performance.

## Output checks

Run `python verify.py "$PILOT"` after the long-echo run exits. The check is
pinned to the fMRIPrep 26.0 directory layout. It requires the correct Hz field,
four linked summaries, GRE resampling provenance in native and T1w spaces,
matching mask geometry, complete confounds row counts, and fully readable
time series. It reports field agreement before and after eroding the common
field mask by one voxel, and run-wise absolute shift percentiles. These are
diagnostics, not evidence of superior registration. Inspect the mask edges.

## Regional reference comparison

This separate check requires a **reference run with MNI152NLin2009cAsym
normalization** (not produced by the two-space launcher). Use the fMRIPrep
derivative root, original work root, and a fresh private output directory.
The Harvard-Oxford 25% subcortical atlas from
[TemplateFlow](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_res-01_atlas-HOSPA_desc-th25_dseg.nii.gz)
is checked by SHA-256. Do not commit the atlas or rendered comparisons.

```bash
python compare.py "$DERIVATIVES" "$WORK" "$ATLAS" "$QC" "$SUB"
cp review.html "$QC/"
```

Open the copied review.html locally. No web server or external assets are
required. Keep the HTML beside the four PNG files. The toggle uses the
actual input and output of unwarp_boldref, with the same N4 correction and
display window. It is not a separately registered SDC-off pipeline. T1w
reslicing is checked against the report reference. Atlas labels are mapped
with nearest-neighbor interpolation to the functional grid. Slices maximize
atlas area at two levels per region, independent of the correction result.
Teal outlines are only guides; they are not individual segmentations or
the final RSA masks. Striatum combines caudate, putamen and accumbens.

If accumbens coverage is unexpectedly low, run
`python mask_check.py "$DERIVATIVES/$SUB" "$ATLAS" "$QC"` with the same
transform and atlas. The diagnostic selects the slice with most excluded
accumbens voxels for each run (largest atlas section if none are excluded).
Its counts are on the functional grid, not the T1w grid used for common
coverage. A visible reference signal alone does not justify editing masks.

Coverage uses the **entire** atlas region mapped to the anatomical grid as
denominator, not just voxels within the acquired slab. The numerator is
geometric field of view, brain mask, or intersection of all four brain masks.
None tests whether the signal is usable. Displacement is absolute Hz times
readout time times phase-encoding spacing. The exploratory edge score sums
absolute voxelwise gradient dot products divided by the product of the two
gradient-array norms in the dilated region within the corrected mask. It is
not independent of corrected-image registration. Assess local anatomical
alignment, signal loss and ROI coverage before considering group processing.

## Study ROI mask audit

Use the same atlas and normalization as above, the retained fMRIPrep work
directory, and the four binary study masks (`a_hpc`, `p_hpc`, `executive_7sub`,
`limbic_7sub`, all `.nii.gz`) under `MASKS`. Their 2 mm grid matches FSL MNI152;
treating them as MNI152NLin6Asym is an assumption to verify with the original
analysis, not something the affine proves. Set `BRIDGE` to the SHA-checked
[TemplateFlow transform to 2009c](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5).
Nearest-neighbor label mapping is a coverage check, not a reconstruction of
the notebook's resampling, threshold or final feature set.

Use fresh private paths for all outputs. Run the probe only with the same
`FMRIPREP_IMAGE` as the original processing. Omit the first and last commands
and the `--probes` option for a saved-mask audit alone.

```bash
umask 077
bash bet_probe.sh "$WORK" "$SUB" "$PROBES"
python roi_audit.py "$DERIVATIVES/$SUB" "$WORK" "$MASKS" "$ATLAS" "$BRIDGE" \
  "$QC/coverage.json" --probes "$PROBES" --signal
python study_panels.py "$DERIVATIVES/$SUB" "$MASKS" "$ATLAS" "$BRIDGE" \
  "$PROBES" "$QC/striatum.png"
```

- `runs` attributes each missing native ROI voxel to the first excluding
  stage (BET, then AFNI). Slab fractions and `common` use the full T1w ROI
  denominator; common coverage requires inclusion in all four runs.
- `--signal` reads 326 volumes of each native preprocessed series. The median
  of voxelwise mean / sample SD is descriptive only, without detrending.
  Constant signals are scored as zero and counted with nonpositive values.
- The probe checks exact BET and final-mask replay. It compares first-pass
  BET before unwarping on the same grid (not an independent registration),
  then tests a lower threshold and slice padding with the AFNI pass. Padding
  is cropped off before AFNI; it cannot recover unacquired slices.
- Panels deliberately highlight baseline exclusions in informative run 01,
  using area to break ties. Compare changes outside the ROIs too. These
  alternatives are diagnostic only; do not patch masks into derivatives or
  assume previously estimated registrations or confounds remain valid.

Run `python -m pytest -q test_roi_audit.py` with the scientific dependencies
above to check mapping order, signal decoding, stage attribution and slices.

### T1w composition of the added mask

After BET and AFNI finish, run the tissue audit on the same participant:

```bash
python tissue_audit.py "$DERIVATIVES/$SUB" "$PROBES" "$QC/tissue.json"
```

The script checks that replaying the original settings reproduces the
exported mask, then separates added, removed and retained voxels. Added
means padded minus baseline, not the net change in mask size. It checks
the anatomical segmentation labels against high-probability T1w tissue
voxels and maps labels and the brain mask into each corrected run with
nearest-neighbor interpolation and the existing registration.

For each set, divide `GM_WM` by `total` for the fraction labeled gray or
white matter. CSF, unlabeled locations inside the anatomical mask and
locations outside it are counted separately. The sensitivity estimate
`weighted_GM_WM / total` uses linearly interpolated GM and WM probabilities,
zero outside the anatomical mask. The pooled denominator counts run-voxels,
not unique anatomical locations. These metrics depend on segmentation and
registration and cannot establish functional signal quality. Use
`python -m pytest -q test_tissue_audit.py` for synthetic checks.

## Padded cohort

Use only the original imaging cohort, without tracking exclusions. No eye
records are read. This is a study-specific change to **fMRIPrep 26.0.0**;
report it in addition to the standard boilerplate. Leave the SIF, scanner
data, original pilots and previous derivatives unchanged.

The executable `padded_bet.sh` is bound read-only as a private command named
`bet` inside the container and prepended to PATH. All calls except first-pass
BET in the **post-unwarp** BOLD skull-strip workflow execute the stock BET.
The adapter requires the observed command signature and 30 slices at 1.8 mm.
It duplicates each end slice 13 times, runs BET at 0.20 with mask output,
crops both image and mask back to the 30 acquired slices and restores
reference geometry before AFNI. No padded samples enter the BOLD time
series. Registration, resampling, confounds and the final masks are
recomputed in fresh work directories. Never patch existing derivatives.

Run with the pilot dependencies and environment above. MODELS is the
archived imaging participant directory, not the behavioral cohort. Use
absolute paths. Keep BIDS, the private BATCH, and the lab archive separate.
Use two previously audited participants as FIRST and SECOND, including the
sub- prefix. Confirm the image, reference transformations and slab inputs
before launching. Stage a fresh copy of scripts to freeze the job version.

```bash
umask 077
mkdir -p "$BATCH"/{scripts,refs,jobs,logs}
cp *.py *.sh "$BATCH/scripts/"
cp "$MASKS"/{a_hpc,p_hpc,executive_7sub,limbic_7sub}.nii.gz "$ATLAS" "$BRIDGE" "$BATCH/refs/"
cd "$BATCH"
sha256sum scripts/*.py scripts/*.sh "$FMRIPREP_IMAGE" > logs/software.sha256
python -B scripts/prepare_cohort.py "$BIDS" "$MODELS" "$BATCH"
python -B -u scripts/cohort.py "$BATCH" "$FIRST" "$SECOND" > logs/cohort.log 2>&1
```

Use a dedicated detached tmux session for the last command on Linux.
The queue uses two staggered workers, each with 16 processes, eight
OpenMP threads and a 30,000 MB scheduling budget (not a hard cap).
Each start requires at least 36 GiB available memory and 70 GiB free disk.
Staging checks the expected cohort size and image geometry. Review membership
and field estimates before launch. The queue refuses existing workspaces.
The initial pair must pass validation, fMRIPrep, field and volume verification,
all four in-workflow padding checks, BET/AFNI intersection verification and
at least 80% common T1w coverage in each study striatal ROI before release.
This is an operational review gate, not a participant exclusion rule.

Inspect each job's status.json, logs, checks.json, coverage.json and fMRIPrep
report. Review failures and all flagged regions, including the independent
accumbens comparator. Common T1w coverage uses the **exported T1w masks**
intersected across the four runs; common uses native masks projected into
anatomical space. Compare registration, brain boundaries, signal, confounds
and coverage with the pilot before group modeling. If the initial gate fails,
the remaining jobs stay queued. Use a fresh batch after investigating; do
not overwrite partial outputs or mistake an ended session for success.

### Optional third slot

On a Linux host with sufficient headroom, after both initial cases pass and
the main queue releases the rest, start one extra process in a separate
detached session using the same environment. Both launch paths must already
use the lock-aware version of run.sh. Keep the marker for the full batch.

```bash
cd "$BATCH"
touch logs/enable-prefetch
python -B -u scripts/prefetch.py "$BATCH" "$FIRST" "$SECOND" > logs/prefetch.log 2>&1
```

The optional process takes unstarted cases from the back, leaving the next
two for the original queue. It uses the same fMRIPrep settings and resource
checks, also waiting when one-minute load exceeds 32. A singleton lock limits
this to one additional worker. A per-job flock serializes processing and
handoff. Only a marked success with matching label, exit code, extraction
checksum and output directories can skip the processing step. Integrity
and coverage still run in the original queue. This worker stops on failure.

The main queue owns status.json. A queued case with logs/pilot.log but no
logs/pilot.exit is preprocessing ahead of the main queue. A logs/prefetched
marker and zero pilot exit mean preprocessing finished, **not** QC. Only
the main queue can mark a participant complete. Keep individual log files
and check the overall exit status for both sessions.

### Opportunistic fourth slot

For a dedicated Linux host with 48 logical CPUs and 128 GiB RAM, optionally
run `python -B -u scripts/opportunistic.py "$BATCH" "$FIRST" "$SECOND"`
in a separate detached session under the same lock-enabled setup. This
worker takes the penultimate unstarted job, leaving the primary pair and
third slot their usual choices. It uses nice 12, eight processes and
20,000 MB scheduling memory. Total requested parallelism can exceed
the logical CPU count during bursts; these are not hard resource limits.

Require three samples one minute apart with at least 46 GiB available,
2 GiB swap free, no new swap-out between samples, one-minute load below
30, memory PSI some avg60 below 0.5 percent, and 160 GiB free disk at
launch. The guard controls admission only and never interrupts running
jobs. Hold messages are expected. This slot leaves QC to the main queue.

### Anterior hippocampal slice coverage

After the trialwise order check, use the pilot dependencies plus pandas
2.2.3 and a new private output directory. This diagnostic does not change
masks, registrations or QC.

```bash
python slab_support.py "$BATCH" "$SUB" "$PRIVATE/new-slab-check"
```

Read the exported masks on the functional T1w grid and map the study ROI
through the run and volume-specific motion pullbacks. The 30-slice stack
covers continuous indices [-0.5, 29.5); the j- field correction is in-plane.
Compare geometric support with the actual resampled signal and the static
mask. For the last scan, compare the registration with independent rigid
EPI-to-EPI fits anchored to each earlier scan.

The JSON uses full bilateral ROI counts, a four-mask intersection and
within-run sampling fractions. The TSV and plot use acquisition order;
the first FD is displayed as zero and omitted from the mean when missing.
The slice-center criterion is a geometric diagnostic, not a guarantee of
interpolation quality or a participant exclusion rule. Separate motion
and signal-quality checks are still needed.

### Comparing the main and guessing slabs

For complete six-series conversion manifests, run the following on the
private host. Use new output directories. The first script reads scanner
series order and compares raw and converted grids. The second plots matched
brain-only sections. Repeat `--pair` with another subject and QC directory
to add a joint comparison.

```bash
python slab_registration.py "$BATCH" "$GUESS" "$CONVERTED" "$SUB" "$QC"
MPLBACKEND=Agg python registration_panels.py "$BATCH" "$GUESS" "$CONVERTED" \
  "$PANELS" --pair "$SUB" "$QC"
```

In geometry.tsv, offset is the displacement of the scanner slab center
along the first run's slice normal. The last_main_pose_fraction holds the
final main-task head transform fixed and changes the grid; last_main_grid_fraction
does the reverse. These are geometric scenarios, not estimates of missing
signal. The pose term includes any residual registration error.

In alignment.tsv, compare rigid EPI fits to the relative transform through
T1w. A third path to the final run goes via the first guessing run. Each
row uses the same interior voxels across paths for intensity correlation.
Inspect those correlations alongside the median disagreement at ROI
locations and the overlays: direct optimization can fail. The EPI checks
test relative registration, not the absolute atlas placement. Neither
script changes a transform, a mask or the participant roster.
