# GRE fieldmap pilot

Experimental, one-participant processing and visual QC for the Rutgers partial-slab
reward data. This is separate from the OpenNeuro benchmark. Keep all inputs,
derivatives, participant labels, manifests, logs, figures and work directories
outside Git and in restricted storage. These scripts are not a group launcher.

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
