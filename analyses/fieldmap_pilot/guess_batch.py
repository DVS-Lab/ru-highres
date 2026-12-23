"""Private guessing-only padded batch; never modify the main-task release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import filecmp
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import traceback

import nibabel as nib
import numpy as np

from cohort import check_field, headroom, status
from padded_qc import verify_padding
from stage import TASKS, check, sidecar, stage, write_json
from verify import verify


def roster(bids, original, extension, review):
    included, unmatched = {}, {}
    for batch, model, size in [
        (original, review / "film24", 19),
        (extension, extension / "film24", 2),
    ]:
        subjects = json.loads((batch / "participants.json").read_text())
        check(len(set(subjects)) == len(subjects) == size, "Unexpected main cohort")
        for sub in subjects:
            check(sub not in included and sub not in unmatched, "Duplicate participant")
            folder = bids / sub / "func"
            files = sorted(folder.glob("*_task-card*_bold.nii.gz"))
            if len(files) != 2:
                unmatched[sub] = len(files)
                continue
            for i, f in enumerate(files, 1):
                im = nib.load(f)
                meta = json.loads(sidecar(f).read_text())
                check(
                    f.name == f"{sub}_task-card_run-{i:02}_bold.nii.gz"
                    and im.shape == (128, 128, 30, 272)
                    and np.allclose(im.header.get_zooms()[2:], (1.8, 2))
                    and meta["TaskName"] == "card"
                    and meta["PhaseEncodingDirection"] == "j-"
                    and np.isclose(meta["TotalReadoutTime"], 0.0438149)
                    and np.isclose(meta["EchoTime"], 0.028)
                    and len(meta["SliceTiming"]) == 30,
                    "Unexpected guessing acquisition",
                )
                check(
                    f.with_name(
                        f.name.replace("_bold.nii.gz", "_events.tsv")
                    ).is_file(),
                    "Missing events",
                )
            for task in TASKS:
                for i in (1, 2):
                    p = model / sub / f"{task}_{i}.feat"
                    record = json.loads((p / "checked.json").read_text())
                    check(
                        (
                            record["subject"],
                            record["task"],
                            record["run"],
                            record["realignment_terms"],
                        )
                        == (sub, task, i, 24),
                        "Main FILM mismatch",
                    )
            included[sub] = {
                "batch": str(batch.resolve()),
                "model": str(model.resolve()),
            }
    check(
        len(included) == 19 and len(unmatched) == 2,
        "Reconcile changed cohort before launch",
    )
    return included, unmatched


def prepare(bids, job, main):
    sub = job.name
    (job / "logs").mkdir(parents=True, mode=0o700)
    status(job, "staging")
    stage(bids, sub, job / "pilot", tasks=("card",))
    check_field(json.loads((job / "pilot/estimate.json").read_text()))
    old = main / "pilot/input" / sub
    new = job / "pilot/input" / sub
    for pattern in ("anat/*_T1w.nii.gz", "fmap/*_magnitude.nii.gz"):
        (a,) = old.glob(pattern)
        (b,) = new.glob(pattern)
        check(filecmp.cmp(a, b, shallow=False), "Different anatomical or GRE source")
    field = Path("fmap") / f"{sub}_fieldmap.nii.gz"
    np.testing.assert_allclose(
        nib.load(old / field).get_fdata(), nib.load(new / field).get_fdata(), atol=1e-4
    )
    # Isolate the prior T1 processing; never offer old BOLD or fieldmap derivatives for reuse.
    src = main / "derivatives"
    out = job / "anatomy"
    shutil.copytree(src / sub / "anat", out / sub / "anat")
    shutil.copyfile(src / "dataset_description.json", out / "dataset_description.json")
    status(job, "queued")


def audit(job, main):
    status(job, "checking")
    summary = verify(job, guessing=True)
    verify_padding(job, tasks=("card",))
    sub = job.name
    func = job / "derivatives" / sub / "func"
    (ref,) = (job / "anatomy" / sub / "anat").glob("*desc-preproc_T1w.nii.gz")
    log = (job / "logs/pilot.log").read_text()
    # With --derivatives the T1 is read in place, not necessarily copied to the output.
    check(
        f"t1w_preproc: /anatomy/{sub}/anat/{ref.name}" in log
        and "ANAT Found preprocessed T1w - skipping Stage 1" in log
        and filecmp.cmp(ref, main / "anat" / ref.name, shallow=False),
        "Missing evidence of shared anatomy",
    )
    masks = sorted(func.glob("*_space-T1w_desc-brain_mask.nii.gz"))
    check(len(masks) == 2, "Missing guessing masks")
    ref = nib.load(masks[0])
    other = nib.load(
        main / "func" / f"{sub}_task-affective_run-01_space-T1w_desc-brain_mask.nii.gz"
    )
    check(other.shape == ref.shape, "Main and guessing grids differ")
    np.testing.assert_allclose(ref.affine, other.affine, atol=1e-4)
    common = np.ones(ref.shape, bool)
    for f in masks:
        m = nib.load(f)
        np.testing.assert_allclose(m.affine, ref.affine, atol=1e-4)
        common &= m.get_fdata() > 0
    check(common.any(), "Empty common slab")
    summary["common_voxels"] = int(common.sum())
    write_json(job / "checks.json", summary)
    status(job, "complete", common_voxels=summary["common_voxels"])


def run(
    bids, original, extension, review, out, workers, sentinels, stage_only, recheck
):
    scripts = Path(__file__).resolve().parent
    for cmd in ("bids-validator", "deno", "apptainer", "jq"):
        check(shutil.which(cmd), f"Missing {cmd}")
    for key in ("FS_LICENSE", "FMRIPREP_IMAGE", "TEMPLATEFLOW_HOME"):
        check(Path(os.environ[key]).exists(), key)
    wrapper = scripts / "padded_bet.sh"
    check(os.access(wrapper, os.X_OK), "Missing padded extraction")
    cohort, unmatched = roster(bids, original, extension, review)
    check(
        len(set(sentinels)) == 2 and set(sentinels) <= set(cohort),
        "Choose an eligible pair",
    )
    if recheck:
        check((out / "launch.lock").exists(), "No previous batch")
    if not out.exists():
        out.mkdir(mode=0o700)
        write_json(out / "sources.json", cohort)
        write_json(out / "unmatched.json", unmatched)
        write_json(out / "participants.json", list(cohort))
        for sub, info in cohort.items():
            prepare(bids, out / "jobs" / sub, Path(info["batch"]) / "jobs" / sub)
    check(json.loads((out / "sources.json").read_text()) == cohort, "Cohort changed")
    jobs = out / "jobs"

    def main(sub):
        return Path(cohort[sub]["batch"]) / "jobs" / sub / "derivatives" / sub

    for sub in cohort:
        state = json.loads((jobs / sub / "status.json").read_text())["step"]
        if recheck and sub in sentinels and state in ("failed", "complete"):
            audit(jobs / sub, main(sub))
            continue
        check(
            state == "queued",
            "Not a fresh staged batch",
        )
    print("Staged", len(cohort), "unmatched", len(unmatched), flush=True)
    if stage_only:
        return
    env = dict(
        os.environ,
        PADDED_BET=str(wrapper),
        RU_NPROCS="10",
        RU_MEM_MB="16000",
        OMP_NUM_THREADS="2",
    )
    lock = threading.Lock()

    def process(sub):
        job = jobs / sub
        try:
            status(job, "waiting")
            with lock:
                for _ in range(720):
                    if headroom(job) and shutil.disk_usage(job).free > 110 * 2**30:
                        break
                    time.sleep(30)
                else:
                    raise RuntimeError("Resource hold")
                status(job, "fmriprep")
                proc = subprocess.Popen(
                    ["bash", scripts / "run.sh", job, sub[4:]],
                    env=dict(env, MPLCONFIGDIR=str(job / "tmp/mpl")),
                )
                time.sleep(25)
            check(proc.wait() == 0, "Inspect pilot log")
            audit(job, main(sub))
            return True
        except Exception:
            traceback.print_exc()
            status(job, "failed")
            return False

    guard = "recheck.lock" if recheck else "launch.lock"
    with (out / guard).open("x"), ThreadPoolExecutor(workers) as pool:
        if not recheck:
            initial = list(pool.map(process, sentinels))
            check(all(initial), "Sentinel failure; remaining runs withheld")
        else:
            check(
                all(
                    json.loads((jobs / s / "status.json").read_text())["step"]
                    == "complete"
                    for s in sentinels
                ),
                "Sentinels not verified",
            )
        checks = list(pool.map(process, [s for s in cohort if s not in sentinels]))
        check(all(checks), "One or more runs failed")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bids", "original", "extension", "review", "out"):
        parser.add_argument(key, type=lambda f: Path(f).resolve())
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--sentinels", nargs=2, required=True)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="Recheck both finished sentinels before releasing untouched jobs",
    )
    run(**vars(parser.parse_args()))
