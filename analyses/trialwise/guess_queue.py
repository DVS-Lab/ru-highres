"""Follow the padded guessing batch, dispatch FILM and publish paired transfer summaries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from feat_queue import capacity, save_table
from feedback import check
from film_motion import checked
from guessing_transfer import summarize
from manuscript_stats import tsv
from pilot import SOURCES


def launch(batch, sub, step):
    root = batch / "film24"
    args = ["--score", sub] if step == "score" else ["--fit", sub, str(step)]
    with (root / f"{sub}_{step}.log").open("a") as out:
        cmd = [
            sys.executable,
            "-B",
            "-u",
            Path(__file__).with_name("guess_film.py"),
            batch,
            *args,
        ]
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True)


def validate(frame, subjects):
    expected = pd.MultiIndex.from_product(
        [subjects, list(SOURCES), ["mean", "pattern"]]
    ).sort_values()
    check(
        frame.set_index(["subject", "roi", "mode"], verify_integrity=True)
        .sort_index()
        .index.equals(expected)
        and frame.coverage.between(0, 1, inclusive="right").all()
        and frame.held_out_auc.between(0, 1).all(),
        "Incomplete or mismatched scores",
    )


def follow(batch, exit_file, workers):
    root = batch / "film24"
    root.mkdir(exist_ok=True, mode=0o700)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(subjects) == len(set(subjects)) == 19, "Wrong guessing cohort")
    for sub in subjects:
        for i in (1, 2):
            check(
                (batch / "labels" / f"{sub}_{i}.tsv").is_file(), "Missing trial audit"
            )
    active, failed, done = {}, {}, {}
    deadline = time.monotonic() + 96 * 3600
    with (root / "queue.lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for key, future in list(active.items()):
                if future.done():
                    if future.exception():
                        failed[key[0]] = str(future.exception())
                        print("Failed", key, failed[key[0]], flush=True)
                    del active[key]
            ready = []
            finished = 0
            for sub in subjects:
                if sub in failed:
                    continue
                if sub in done:
                    finished += 2
                    continue
                job = batch / "jobs" / sub
                step = json.loads((job / "status.json").read_text())["step"]
                if step != "complete":
                    if exit_file.exists():
                        # Re-read status after observing the terminal marker.
                        if (
                            json.loads((job / "status.json").read_text())["step"]
                            != "complete"
                        ):
                            failed[sub] = "Not released by preprocessing"
                    continue
                complete = 0
                for i in (1, 2):
                    folder = root / sub / f"card_{i}.feat"
                    if (sub, i) in active:
                        continue
                    if folder.exists():
                        record = checked(folder, (sub, "card", i))
                        check(
                            record["realignment_terms"] == 24
                            and record["volumes"] == 272,
                            "Wrong fit",
                        )
                        complete += 1
                    else:
                        ready.append((sub, i))
                finished += complete
                if complete != 2 or (sub, "score") in active:
                    continue
                path = root / f"{sub}.tsv"
                if not path.exists():
                    ready.insert(0, (sub, "score"))
                else:
                    frame = tsv(path)
                    validate(frame, [sub])
                    done[sub] = frame
                    print(time.ctime(), len(done), "participants decoded", flush=True)
                    save_table(
                        root / "interim.tsv",
                        pd.concat(list(done.values()), ignore_index=True),
                    )
            if ready and len(active) < workers and capacity(root):
                key = ready[0]
                print(time.ctime(), "launch", key, flush=True)
                active[key] = pool.submit(launch, batch, *key)
            summary = dict(
                fits=finished,
                scored=len(done),
                active=list(active),
                failed=failed,
                ready=len(ready),
            )
            tmp = root / "status.tmp"
            tmp.write_text(json.dumps(summary, indent=2))
            tmp.replace(root / "status.json")
            if len(done) + len(failed) == len(subjects) and not active:
                break
            check(time.monotonic() < deadline, "Check resources or upstream status")
            time.sleep(8 if ready else 20)
    check(not failed, "Review held participants; no complete-cohort summary")
    frame = pd.concat([done[s] for s in subjects], ignore_index=True)
    validate(frame, subjects)
    summarize(root, frame)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("exit_file", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    follow(a.batch.resolve(), a.exit_file.resolve(), a.workers)
