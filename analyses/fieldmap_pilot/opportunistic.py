"""Low-priority fourth fMRIPrep slot for a lock-enabled padded cohort."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cohort import check_field
from prefetch import ready
from stage import check


def candidate(batch, subjects):
    unused = []
    for label in subjects:
        job = batch / "jobs" / label
        step = json.loads((job / "status.json").read_text())["step"]
        if step == "queued" and not (job / "logs/pilot.log").exists():
            unused.append(job)
    # The primary pair work from the front, the third slot takes the very last job.
    return unused[-2] if len(unused) >= 4 else None


def snapshot():
    memory = {
        s.split(":")[0]: int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
    }
    vm = dict(s.split() for s in Path("/proc/vmstat").read_text().splitlines())
    psi = Path("/proc/pressure/memory").read_text().splitlines()[0]
    return dict(
        available=memory["MemAvailable"] / 2**20,
        swap_free=memory["SwapFree"] / 2**20,
        swap_out=int(vm["pswpout"]),
        load=os.getloadavg()[0],
        pressure=float(psi.split()[2].split("=")[1]),
    )


def room(samples, free_gib):
    return (
        len(samples) == 3
        and free_gib >= 160
        and samples[0]["swap_out"] == samples[-1]["swap_out"]
        and all(
            s["available"] >= 46 and s["swap_free"] >= 2 and s["load"] < 30 and s["pressure"] < 0.5
            for s in samples
        )
    )


def launch(batch, initial):
    batch = batch.resolve()
    scripts = Path(__file__).resolve().parent
    check(scripts == batch / "scripts", "Run the staged script")
    subjects = json.loads((batch / "participants.json").read_text())
    ready(batch, subjects, initial)
    logs = batch / "logs"
    check((logs / "enable-prefetch").is_file(), "Shared lock required")
    env = dict(
        os.environ,
        RU_PREFETCH="1",
        PADDED_BET=str(scripts / "padded_bet.sh"),
        RU_NPROCS="8",
        RU_MEM_MB="20000",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="2",
    )
    with (logs / "opportunistic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        samples = []
        while not (logs / "cohort.exit").exists():
            job = candidate(batch, subjects)
            if job is None:
                return
            samples = (samples + [snapshot()])[-3:]
            if not room(samples, shutil.disk_usage(job).free / 2**30):
                print(time.ctime(), "holding", samples[-1], flush=True)
                time.sleep(60)
                continue
            check_field(json.loads((job / "pilot/estimate.json").read_text()))
            print(time.ctime(), job.name, "preprocessing", samples[-1], flush=True)
            subprocess.run(
                ["nice", "-n", "12", "bash", scripts / "run.sh", job, job.name[4:]],
                env=dict(env, MPLCONFIGDIR=str(job / "tmp/mpl")),
                check=True,
            )
            print(time.ctime(), job.name, "returned to QC queue", flush=True)
            samples = []


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("initial", nargs=2)
    launch(**vars(parser.parse_args()))
