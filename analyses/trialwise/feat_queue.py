"""Follow QC and publish matched whole-brain FILM versus ROI OLS reliability."""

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

import numpy as np
import pandas as pd

from estimates import grid_rois
from feedback import TASKS, check
from reliability import metrics, correlation


def compare(batch, sub, tasks):
    root = batch / "feat-lsa" / sub
    first = batch / "first-level"
    grid = np.load(first / "results" / sub / "grid.npz")
    audit = first / "reliability" / sub
    baseline = pd.read_csv(audit / "scores.tsv", sep="\t")
    rows = []
    for task in tasks:
        table = pd.read_csv(first / "results" / sub / f"{task}_events.tsv", sep="\t")
        runs = []
        for run in (1, 2):
            key = f"{task}_{run}"
            path = root / (key + ".feat")
            check((path / "checked.json").exists(), "Missing FILM run")
            records = pd.read_csv(path / "trials.tsv", sep="\t")
            expected = table[table.run == run]
            check(
                np.array_equal(records.pe, np.arange(1, len(expected) + 1))
                and all(
                    np.array_equal(records[c], expected[c])
                    for c in ("beta_row", "trial", "legacy_level", "scan", "run")
                ),
                "Trial mismatch",
            )
            film = np.load(path / "roi_psc.npy")
            ols = np.load(audit / f"{key}_lsa_betas.npy")
            check(
                film.shape == ols.shape == (len(records), len(grid["indices"])),
                "Mismatched patterns",
            )
            labels = records.legacy_level.to_numpy()
            runs.append((labels, film, ols))
        for roi in grid_rois(grid):
            vox = grid[roi]
            methods = {}
            for i, name in [(1, "film"), (2, "ols")]:
                levels = np.stack(
                    [[r[i][r[0] == k][:, vox].mean(axis=0) for k in range(1, 5)] for r in runs]
                )
                methods[name] = metrics(levels)
            base = baseline[
                (baseline.task == task) & (baseline.model == "lsa") & (baseline.roi == roi)
            ]
            check(len(base) == 1, "Missing baseline")
            row = dict(subject=sub, task=task, roi=roi, voxels=int(vox.sum()))
            for metric, value in methods["film"].items():
                old = methods["ols"][metric]
                np.testing.assert_allclose(old, base[metric].iloc[0], atol=1e-8)
                row.update(
                    {f"film_{metric}": value, f"ols_{metric}": old, f"delta_{metric}": value - old}
                )
            row["same_trial_median_r"] = np.median(
                [correlation(a[vox], b[vox]) for _, f, o in runs for a, b in zip(f, o, strict=True)]
            )
            rows.append(row)
    save_table(root / "paired.tsv", pd.DataFrame(rows))


def save_table(path, frame):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, sep="\t", index=False, na_rep="n/a")
    tmp.replace(path)


def worker(batch, sub, task, run):
    cmd = [
        sys.executable,
        "-B",
        Path(__file__).with_name("feat_lsa.py"),
        batch,
        sub,
        task,
        str(run),
    ]
    with (batch / "feat-lsa/logs" / f"{sub}_{task}_{run}.log").open("a") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def capacity(root):
    info = Path("/proc/meminfo").read_text().splitlines()
    free = int(next(s for s in info if s.startswith("MemAvailable:")).split()[1])
    return free >= 20 * 1024**2 and shutil.disk_usage(root).free > 140 * 2**30


def tasks_for_subject(batch, sub, upstream, ended):
    if upstream != "complete":
        if upstream in ("review", "failed", "blocked", "error"):
            return upstream
        return "blocked" if ended else "waiting"
    if not (batch / "first-level/reliability" / sub / "audit.json").is_file():
        return "blocked" if ended else "waiting"
    return [(sub, task, r) for task in TASKS for r in (1, 2)]


def follow(batch, pilots, workers):
    root = batch / "feat-lsa"
    first = batch / "first-level"
    subjects = json.loads((batch / "participants.json").read_text())
    check(
        len(subjects) == len(set(subjects)) == 19
        and len(set(pilots)) == 2
        and set(pilots) <= set(subjects),
        "Wrong cohort or pilot labels",
    )
    active = {}
    failures = set()
    statuses = {}
    published = {}
    deadline = time.monotonic() + 72 * 3600
    with (root / "queue.lock").open("a") as lock, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            ended = (first / "logs/reliability-v2.exit").exists() or time.monotonic() >= deadline
            upstream = json.loads((first / "status.json").read_text())
            check(set(subjects) == set(upstream), "Upstream cohort mismatch")
            for key in list(active):
                if active[key].done() and active.pop(key).result() != 0:
                    failures.add(key[0])
            released = all(statuses.get(s) == "complete" for s in pilots)
            changed = False
            pending = []
            for sub in subjects:
                if statuses.get(sub) == "complete":
                    continue
                runs = tasks_for_subject(batch, sub, upstream[sub], ended)
                if sub in failures:
                    step = "error"
                elif not released and sub not in pilots:
                    step = "pilot_gate"
                elif isinstance(runs, str):
                    step = runs
                else:
                    done = []
                    missing = []
                    try:
                        for key in runs:
                            _, task, r = key
                            path = root / sub / f"{task}_{r}.feat"
                            if key in active:
                                continue
                            if not path.exists():
                                missing.append(key)
                                continue
                            check((path / "checked.json").exists(), f"Incomplete output: {path}")
                            done.append(key)
                        complete = [
                            task for task in TASKS if all((sub, task, i) in done for i in (1, 2))
                        ]
                        if complete and complete != published.get(sub):
                            compare(batch, sub, complete)
                            published[sub] = complete
                            changed = True
                        pending.extend(missing)
                        step = "complete" if len(done) == 4 else "ready"
                        if any(k[0] == sub for k in active):
                            step = "running"
                        if step == "ready" and time.monotonic() >= deadline:
                            step = "blocked"
                    except Exception:
                        traceback.print_exc()
                        failures.add(sub)
                        step = "error"
                if statuses.get(sub) != step:
                    print(time.ctime(), sub, step, flush=True)
                statuses[sub] = step
            if changed:
                save_table(
                    root / "paired.tsv",
                    pd.concat([pd.read_csv(root / s / "paired.tsv", sep="\t") for s in published]),
                )
            halt = any(
                statuses[s] not in ("complete", "running", "ready", "waiting") for s in pilots
            )
            # Start at most one new run per poll to avoid bursts of NIfTI reads.
            if not halt and len(active) < workers and capacity(root):
                for key in sorted(pending, key=lambda k: (k[1], k[2])):
                    if statuses[key[0]] == "blocked":
                        continue
                    print(time.ctime(), *key, "starting", flush=True)
                    active[key] = pool.submit(worker, batch, *key)
                    statuses[key[0]] = "running"
                    break
            tmp = root / "status.tmp"
            tmp.write_text(json.dumps(statuses, indent=2) + "\n")
            tmp.replace(root / "status.json")
            if halt:
                return 1
            if not set(statuses.values()) & {"waiting", "pilot_gate", "ready", "running"}:
                return int(any(s != "complete" for s in statuses.values()))
            time.sleep(10 if active or not released else 60)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("pilots", nargs=2)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    raise SystemExit(follow(**vars(p.parse_args())))
