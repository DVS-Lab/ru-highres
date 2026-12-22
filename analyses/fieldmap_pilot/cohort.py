"""Bounded, fail-closed launch of a staged padded-extraction cohort on Linux."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stage import check, write_json


def check_field(record):
    low, _, high = record["FieldHzPercentiles1_50_99"]
    check(
        record["MagnitudeEchoTime"] == 0.00765
        and 0.1 < record["MaskFraction"] < 0.55
        and -250 < low < 0 < high < 250,
        "Review GRE estimate",
    )


def preflight(batch, subjects):
    check(len(subjects) == len(set(subjects)) == 19, "Expected 19 unique participants")
    for subject in subjects:
        check(re.fullmatch("sub-[a-zA-Z0-9]+", subject), "Invalid subject label")
        job = batch / "jobs" / subject
        check_field(json.loads((job / "pilot/estimate.json").read_text()))
        check((job / "pilot/input" / subject).is_dir(), "Staging mismatch")
        check(
            not any(
                (job / k).exists() for k in ["work", "derivatives", "logs/pilot.log", "status.json"]
            ),
            "Existing processing attempt",
        )
    for cmd in ("bids-validator", "deno", "apptainer", "jq"):
        check(shutil.which(cmd), f"Missing {cmd}")
    for key in ("FS_LICENSE", "FMRIPREP_IMAGE", "TEMPLATEFLOW_HOME"):
        check(Path(os.environ[key]).exists(), f"Missing {key}")


def status(job, step, **values):
    print(time.strftime("%FT%T%z"), job.name, step, values, flush=True)
    tmp = job / "status.tmp"
    write_json(tmp, dict(step=step, updated=time.time(), **values))
    tmp.replace(job / "status.json")


def headroom(job):
    fields = Path("/proc/meminfo").read_text().splitlines()
    available = int(next(line for line in fields if line.startswith("MemAvailable:")).split()[1])
    return available >= 36 * 1024**2 and shutil.disk_usage(job).free >= 70 * 2**30


def process(job, env, lock):
    scripts = Path(__file__).resolve().parent
    step = "waiting"
    try:
        status(job, step)
        with lock:
            for _ in range(240):
                if headroom(job):
                    break
                time.sleep(30)
            else:
                raise RuntimeError("Insufficient resources for two hours")
            step = "fmriprep"
            status(job, step)
            local = dict(env, MPLCONFIGDIR=str(job / "tmp/mpl"))
            process = subprocess.Popen(["bash", scripts / "run.sh", job, job.name[4:]], env=local)
            # Avoid simultaneous initialization of two containers.
            time.sleep(30)
        check(process.wait() == 0, "Check logs/pilot.log")
        for step, script, args in [
            ("integrity", "verify.py", [job]),
            ("coverage", "padded_qc.py", [job, job.parent.parent / "refs"]),
        ]:
            status(job, step)
            with (job / "logs" / (step + ".log")).open("x") as stream:
                subprocess.run(
                    [sys.executable, "-B", scripts / script, *args],
                    env=local,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        result = json.loads((job / "coverage.json").read_text())
        status(job, "complete", review=result["review"], coverage=result["common_t1w"])
        return True
    except Exception:
        traceback.print_exc()
        status(job, "failed", stage=step)
        return False


def main(batch, sentinels):
    batch = batch.resolve()
    subjects = json.loads((batch / "participants.json").read_text())
    preflight(batch, subjects)
    check(
        len(set(sentinels)) == 2 and set(sentinels) <= set(subjects), "Choose two cohort sentinels"
    )
    wrapper = Path(__file__).resolve().with_name("padded_bet.sh")
    check(os.access(wrapper, os.X_OK), "Missing executable padded BET adapter")
    env = dict(
        os.environ,
        PADDED_BET=str(wrapper),
        RU_NPROCS="16",
        RU_MEM_MB="30000",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2",
    )
    jobs = batch / "jobs"
    for s in subjects:
        status(jobs / s, "queued")
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=2) as pool:

        def submit(group):
            futures = [pool.submit(process, jobs / s, env, lock) for s in group]
            return [f.result() for f in futures]

        check(all(submit(sentinels)), "Initial pair failed; remaining jobs withheld")
        for s in sentinels:
            values = json.loads((jobs / s / "coverage.json").read_text())["common_t1w"]
            check(
                min(values["dorsal"], values["ventral"]) >= 0.8,
                "Initial striatal coverage below review threshold; remaining jobs withheld",
            )
        print("Initial pair passed; releasing remaining jobs", flush=True)
        check(all(submit([s for s in subjects if s not in sentinels])), "Review failed jobs")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("sentinels", nargs=2)
    main(**vars(parser.parse_args()))
