"""Optional single extra preprocessing slot for the active two-worker queue."""

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

from cohort import check_field, headroom
from stage import check


def pending(batch, subjects):
    queue = []
    for label in subjects:
        job = batch / "jobs" / label
        step = json.loads((job / "status.json").read_text())["step"]
        if step == "queued" and not (job / "logs/pilot.log").exists():
            queue.append(job)
    # Stay clear of the next pair and let the primary supervisor drain the tail.
    return queue[-1] if len(queue) > 2 else None


def ready(batch, subjects, initial):
    check(
        len(subjects) == len(set(subjects)) == 19
        and len(set(initial)) == 2
        and set(initial) <= set(subjects),
        "Invalid batch",
    )
    for label in initial:
        job = batch / "jobs" / label
        check(json.loads((job / "status.json").read_text())["step"] == "complete", "QC incomplete")
        coverage = json.loads((job / "coverage.json").read_text())["common_t1w"]
        check(min(coverage["dorsal"], coverage["ventral"]) >= 0.8, "Initial QC failed")


def launch(batch, initial):
    batch = batch.resolve()
    scripts = Path(__file__).resolve().parent
    check(scripts == batch / "scripts", "Run the staged script")
    subjects = json.loads((batch / "participants.json").read_text())
    ready(batch, subjects, initial)
    logs = batch / "logs"
    check((logs / "enable-prefetch").is_file(), "Enable the shared lock before starting")
    env = dict(
        os.environ,
        RU_PREFETCH="1",
        PADDED_BET=str(scripts / "padded_bet.sh"),
        RU_NPROCS="16",
        RU_MEM_MB="30000",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2",
    )
    with (logs / "prefetch.lock").open("a") as singleton:
        fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (logs / "cohort.exit").exists():
            job = pending(batch, subjects)
            if job is None:
                return
            if not headroom(job) or os.getloadavg()[0] > 32:
                time.sleep(60)
                continue
            check_field(json.loads((job / "pilot/estimate.json").read_text()))
            print(time.strftime("%FT%T%z"), job.name, "preprocessing", flush=True)
            subprocess.run(["bash", scripts / "run.sh", job, job.name[4:]], env=env, check=True)
            print(time.strftime("%FT%T%z"), job.name, "returned to QC queue", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("initial", nargs=2)
    launch(**vars(parser.parse_args()))
