"""Follow the padded preprocessing queue, respecting study and ROI-specific gates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from estimates import eligibility
from feedback import check


def run(batch, subject):
    root = batch / "first-level"
    with (root / "logs" / f"{subject}.log").open("a") as stream:
        print(time.ctime(), subject, file=stream, flush=True)
        cmd = [sys.executable, "-B", Path(__file__).with_name("estimates.py"), batch, subject]
        return subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode


def capacity(root):
    free = next(
        line
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    return int(free.split()[1]) > 16 * 1024**2 and shutil.disk_usage(root).free > 75 * 2**30


def follow(batch, workers):
    root = batch / "first-level"
    subjects = json.loads((batch / "participants.json").read_text())
    order = json.loads((root / "order.json").read_text())
    check(len(subjects) == len(set(subjects)) == 19 and set(subjects) == set(order), "Wrong cohort")
    env = {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "2",
        "PYTHONNOUSERSITE": "1",
    }
    os.environ.update(env)
    states = {}
    active = {}
    deadline = time.monotonic() + 48 * 3600
    with (root / "queue.lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = (batch / "logs/cohort.exit").is_file() or time.monotonic() >= deadline
            for sub in subjects:
                before = states.get(sub)
                if before in {"complete", "blocked", "review", "failed", "error"}:
                    continue
                if sub in active:
                    if not active[sub].done():
                        continue
                    finished = active.pop(sub)
                    if finished.result() != 0:
                        states[sub] = "error"
                        print(time.ctime(), sub, "error: see log", flush=True)
                        continue
                try:
                    step = eligibility(batch / "jobs" / sub)
                    if step == "waiting" and ended:
                        step = "blocked"
                    if step == "ready":
                        if (root / "results" / sub / "qc.json").is_file():
                            step = "complete"
                        elif len(active) < workers and capacity(root):
                            step = "estimating"
                            active[sub] = pool.submit(run, batch, sub)
                        elif ended and not active and not capacity(root):
                            step = "blocked"
                except Exception:
                    traceback.print_exc()
                    step = "error"
                states[sub] = step
                if step != before:
                    print(time.ctime(), sub, step, flush=True)
            tmp = root / "status.tmp"
            tmp.write_text(json.dumps(states, indent=2) + "\n")
            tmp.replace(root / "status.json")
            if not any(s in {"ready", "waiting", "estimating"} for s in states.values()):
                return int(any(s != "complete" for s in states.values()))
            time.sleep(10 if active else 60)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=2)
    raise SystemExit(follow(**vars(parser.parse_args())))
