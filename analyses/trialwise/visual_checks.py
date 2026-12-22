"""Follow checked visual FEAT pairs for feedback amplitude and character geometry."""

import argparse
import fcntl
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.stats import rankdata

from feedback import TASKS, check
from feat_queue import save_table
from pilot import responses
from reliability import correlation, metrics
from visual_control import publish, read_patterns, ready

FIRST, SECOND = np.triu_indices(4, 1)
PEAK = float(responses(np.arange(0, 32, 0.001), [0], [1]).max())


def activation(data):
    check(all(np.isfinite(run).all() for run in data), "Invalid trial estimates")
    maps = np.stack([run.mean(axis=0) * PEAK for run in data])
    amp = maps.mean(axis=1)
    return dict(
        peak_1=amp[0],
        peak_2=amp[1],
        peak_mean=amp.mean(),
        median_1=np.median(maps[0]),
        median_2=np.median(maps[1]),
        both_positive=bool((amp > 0).all()),
        map_r=correlation(*maps),
    )


def geometry(levels, pixels):
    # Remove spatial means before differencing. Do not clip negative cross-products.
    spatial = levels - levels.mean(axis=-1, keepdims=True)
    left, right = spatial[:, FIRST] - spatial[:, SECOND]
    distances = np.mean(left * right, axis=1)
    ranks = rankdata(distances)
    model = squareform(rankdata(pixels))
    null = np.array(
        [
            correlation(ranks, model[p[FIRST], p[SECOND]])
            for p in map(np.array, permutations(range(4)))
        ]
    )
    rho = null[0]
    tail = np.mean(null >= rho - 1e-12) if np.isfinite(rho) else np.nan
    return distances, dict(pixel_rho=rho, label_tail=tail)


def analyze(batch, sub, task, pixels, out):
    source = batch / "visual-control" / sub
    previous = pd.read_csv(source / task / "scores.tsv", sep="\t").set_index("region")
    table, labels, _, patterns = read_patterns(batch, sub, task, source)
    alphabet = np.array(list(TASKS[task]))
    scores = []
    pairs = []
    for region, data in patterns.items():
        old = previous.loc[region]
        check(
            (old.subject, old.task, old.features, old.trials)
            == (sub, task, data[0].shape[1], len(table)),
            "Identity audit mismatch",
        )
        keys = dict(subject=sub, task=task, region=region)
        row = dict(**keys, features=old.features, trials=len(table), status=old.status)
        if old.features:
            row.update(activation(data))
        if old.status == "complete":
            levels = np.stack(
                [
                    [a[y == k].mean(axis=0) for k in range(4)]
                    for a, y in zip(data, labels, strict=True)
                ]
            )
            audit = metrics(levels)
            for key in ("mean_r", "centered_r"):
                np.testing.assert_allclose(audit[key], old[key], atol=1e-7)
            neural, result = geometry(levels, pixels)
            row.update(result)
            pairs.append(
                pd.DataFrame(
                    dict(
                        **keys,
                        first=alphabet[FIRST],
                        second=alphabet[SECOND],
                        pixel_rms=pixels,
                        cross_product=neural,
                    )
                )
            )
        scores.append(row)
    if pairs:
        save_table(out / "distances.tsv", pd.concat(pairs, ignore_index=True))
    save_table(out / "checks.tsv", pd.DataFrame(scores))


def read_model(path):
    model = json.loads(path.read_bytes())["tasks"]
    result = {}
    for task, alphabet in TASKS.items():
        values = np.asarray(model[task]["rms"], dtype=float)
        check(
            model[task]["alphabet"] == alphabet
            and values.shape == (6,)
            and np.isfinite(values).all()
            and values.min() > 0
            and np.ptp(values) > 0,
            "Unexpected pixel model",
        )
        result[task] = values
    return result


def follow(batch, watch):
    root = batch / "visual-checks"
    source = batch / "visual-control"
    path = root / "pixels.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    pixels = read_model(path)
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(subjects) == len(set(subjects)) == 19, "Cohort mismatch")
    failed = set()
    deadline = time.monotonic() + 96 * 3600
    with (root / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stamp = root / "model.sha256"
        if not stamp.exists():
            stamp.write_text(digest)
        check(stamp.read_text() == digest, "Use fresh outputs for changed pixel model")
        while True:
            ended = (source / "logs/visual.exit").exists() or time.monotonic() >= deadline
            tables = {"checks": [], "distances": []}
            for sub in subjects:
                for task in TASKS:
                    if (sub, task) in failed:
                        continue
                    try:
                        if not (source / sub / task / "scores.tsv").is_file():
                            if (
                                ended
                                and (batch / "jobs" / sub / "status.json").is_file()
                                and ready(batch, sub, task)
                            ):
                                raise RuntimeError(f"Missing identity results: {sub} {task}")
                            continue
                        if not ready(batch, sub, task):
                            continue
                        dest = root / sub / task
                        if not dest.exists():
                            print(time.ctime(), sub, task, flush=True)
                            dest.parent.mkdir(exist_ok=True)
                            publish(dest, analyze, batch, sub, task, pixels[task])
                        for name, frames in tables.items():
                            file = dest / f"{name}.tsv"
                            if name == "checks" or file.exists():
                                frames.append(pd.read_csv(file, sep="\t"))
                    except Exception:
                        traceback.print_exc()
                        failed.add((sub, task))
            for name, frames in tables.items():
                if frames:
                    save_table(root / f"{name}.tsv", pd.concat(frames, ignore_index=True))
            if not watch or ended:
                print(time.ctime(), "finished", len(tables["checks"]), failed, flush=True)
                return int(bool(failed))
            time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--watch", action="store_true")
    raise SystemExit(follow(**vars(parser.parse_args())))
