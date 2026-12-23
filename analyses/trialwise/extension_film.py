"""Run audited LS-A and both whole-slab FILM models on additional participants."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import estimates
from feat_queue import capacity
from feedback import TASKS, check
from film_motion import checked
from manuscript_stats import tsv
from reliability import measure
from visual_control import coverage, load_atlases, publish


def orders(events, original, extra):
    check(
        len(set(extra)) == len(extra) and set(original).isdisjoint(extra),
        "Repeated participant",
    )
    check(
        set(events.person) == set(original) | set(extra), "Unexpected behavioral cohort"
    )
    result = {}
    for sub, frame in events.groupby("person"):
        check(
            frame.points_first.nunique() == 1
            and frame.points_first.isin([0, 1]).all()
            and set(zip(frame.task, frame.run))
            == {(t, i) for t in TASKS for i in (1, 2)},
            "Missing game or ambiguous order",
        )
        first = int(frame.points_first.iloc[0])
        result[sub] = dict(affective=2 - first, informative=1 + first)
        if sub in original:
            check(result[sub] == original[sub], "Disagrees with existing order")
    return {s: result[s] for s in extra}


def prepare(batch, sub):
    print(time.ctime(), sub, "estimating", flush=True)
    estimates.publish(batch, sub)
    publish(batch / "first-level/reliability" / sub, measure, batch, sub)
    print(time.ctime(), sub, "audited", flush=True)


def fit(batch, job):
    sub, task, run = job
    for model, script, args in [
        ("feat-lsa", "feat_lsa.py", []),
        ("film24", "film_motion.py", [batch / "film24", "--run"]),
    ]:
        check(capacity(batch), "Low memory or disk space")
        print(time.ctime(), model, *job, "started", flush=True)
        log = batch / "logs" / f"{model}_{sub}_{task}_{run}.log"
        with log.open("x") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-u",
                    Path(__file__).with_name(script),
                    batch,
                    *args,
                    sub,
                    task,
                    str(run),
                ],
                check=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        checked(batch / model / sub / f"{task}_{run}.feat", job)
        print(time.ctime(), model, *job, "checked", flush=True)


def run(original, recovery, events, batch, workers):
    extra = json.loads((recovery / "participants.json").read_text())
    previous = json.loads((original / "first-level/order.json").read_text())
    order = orders(tsv(events), previous, extra)
    check(
        extra
        and all(estimates.eligibility(recovery / "jobs" / s) == "ready" for s in extra),
        "Unreleased input",
    )
    batch.mkdir(mode=0o700)
    for name in (
        "jobs",
        "first-level/results",
        "first-level/reliability",
        "first-level/scratch",
        "logs",
        "visual-control",
        "feat-lsa",
        "film24",
    ):
        (batch / name).mkdir(parents=True)
    (batch / "refs").symlink_to((original / "refs").resolve())
    for s in extra:
        (batch / "jobs" / s).symlink_to((recovery / "jobs" / s).resolve())
    (batch / "participants.json").write_text(json.dumps(extra))
    (batch / "first-level/order.json").write_text(json.dumps(order))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        masks = [
            pool.submit(
                publish,
                batch / "visual-control" / s,
                coverage,
                batch,
                s,
                load_atlases(),
            )
            for s in extra
        ]
        list(pool.map(lambda s: prepare(batch, s), extra))
        jobs = [(s, t, i) for t in TASKS for i in (1, 2) for s in extra]
        list(pool.map(lambda job: fit(batch, job), jobs))
        for future in masks:
            future.result()
    print(time.ctime(), "All extension fits and masks checked", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "recovery", "events", "batch"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    run(**vars(parser.parse_args()))
