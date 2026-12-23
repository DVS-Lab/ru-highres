# Reconstructing the archived Rutgers BIDS cohort

This is the parameterized version of the private DICOM conversion, BIDS
assembly and inventory checks for the archived cohort. It is tied to this
acquisition, archived task mapping and event format. It does not download
anything or run fMRIPrep. Do not use a prior analysis directory as an output.
These inputs include non-defaced anatomy. Keep **everything** generated,
including log files, manifests and event tables, in restricted lab storage.

## Setup

Use Python 3.12, numpy 1.26.4, nibabel 5.3.2, pydicom 3.0.1, dcm2niix
v1.0.20241211 on PATH, and the Deno BIDS validator 3.0.1. Supply these
environment variables privately; do not put their values in Git.

| Variable | Purpose |
|---|---|
| RU_ARCHIVED_PROJECT | Existing project containing bids and EVfiles |
| RU_DICOM_ROOT | Scanner root corresponding to the filegroup paths after removing two leading components |
| RU_DICOM_PREFIX | Scanner folder prefix preceding the participant label without sub- |
| RU_HEUDICONV | Hidden HeuDiConv index root with one LABEL/info directory per participant |
| RU_SHORT_ECHO | Single reviewed reference participant, including sub- prefix |
| RU_REBUILD | New, empty, private absolute directory outside the repo and source archives |

The archive must be read-only. Do not change the inputs or settings while
resuming a workspace. Keep adapters and preprocessing derivatives separate.
The conversion uses the archived mapping by series number, not guessed task
order. It checks the DICOM folder membership, participant, GRE protocol and
component, and verifies archived BOLD timing and grid. Unassigned series
are recorded in audit, not added to a task based on run length.

## Reproduction

Run from this directory with the above settings and stop on failure:

```bash
set -eu
umask 077
mkdir -m 700 "$RU_REBUILD"
python convert.py "$RU_SHORT_ECHO"
python assemble.py pilot
bids-validator "$RU_REBUILD/pilot-bids" --format json --max-rows -1 > "$RU_REBUILD/logs/reference.json"
python convert.py
python assemble.py all
bids-validator "$RU_REBUILD/bids" --format json --max-rows -1 > "$RU_REBUILD/logs/cohort.json"
python verify_bids.py > "$RU_REBUILD/audit/bids-verified.json"
```

The converter skips completed participant manifests. Assembly refuses an
existing destination and links only from the new, verified conversions.
Never edit these hardlinked images in place. The paper-task pilot is a
separate subset. Only genuinely short-echo magnitude data are used for
standard phasediff links. Phase and longer-echo magnitude are retained in
sourcedata for the [isolated follow-up](../fieldmap_pilot/README.md).
Only populated tables matched by participant, task and run are included;
missing events are not zero-trial runs. These are archived labels, not
proof of the final models. Check validator warnings as well as exit codes.

The expected counts deliberately pin this archive snapshot: 24 participants,
135 functional runs and 119 event tables. A new snapshot needs a fresh
workspace and independent review before changing those assertions.
`verify_bids.py` reads only, and requires both assembled trees and the
original archive. Run it without redirecting stdout to compare against an
existing inventory without rewriting that inventory.

## Reconcile archive membership

Run the read-only inventory separately, with SciPy installed. Supply the
raw behavioral directory (one numeric subdirectory per participant), the
imaging participants.tsv from the indexed dataset next to its derivatives,
and a new private output filename.

```bash
umask 077
python audit_roster.py "$RU_ARCHIVED_PROJECT" "$BEHAVIOR" "$PARTICIPANTS" "$PRIVATE/roster.tsv"
```

The imaging roster is not proof of enrollment. Keep raw task logs, rank
tables, converted runs, matching confounds, MRIQC records and FEAT design
files separate. The union includes participants outside the imaging roster.
Counts refer only to the specified archive and task models; zero matching
files does not imply a failed scan or a documented exclusion.

The two illustrative motion screens use the upper quartile plus 1.5
interquartile ranges of archived fMRIPrep mean FD, either across available
runs or across complete four-run participant averages within the roster.
Blank means unavailable. Neither reproduces an original MRIQC FD/tSNR
screen. Resolve discrepancies against enrollment records and original QC
decisions before revising inclusion. Check task identity against logs and
scanner chronology before reusing a run label, especially when the number
of preceding series varies. Keep recovery candidates out of the release.
