"""Audit original MATLAB clocks and named cues against the modeled event files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat

from feedback import TASKS, check, read_run
from guess_film import events
from manuscript_stats import tsv


def clock(rows):
    """Recover scheduled intervals independently of the BIDS duration column."""
    hit = rows.lapse.eq(0)
    decision = rows.decisionphase_onset
    feedback = rows.feedback_onset
    check(decision.diff().iloc[1:].gt(0).all(), "Non-monotonic clock")
    check((feedback[hit] > decision[hit]).all(), "Invalid feedback clock")
    # No offset was saved. The next decision bounds the combined feedback + ITI.
    window = (feedback - decision - rows.ISI)[hit]
    outcome = (decision.shift(-1) - feedback - rows.ITI)[hit].dropna()
    check(len(outcome) > 0, "No usable intervals")
    return dict(
        trials=len(rows),
        responses=int(hit.sum()),
        misses=int((~hit).sum()),
        window_s=float(window.median()),
        outcome_s=float(outcome.median()),
        usable_intervals=len(outcome),
        min_isi=float(rows.ISI.min()),
        max_isi=float(rows.ISI.max()),
        min_iti=float(rows.ITI.min()),
        max_iti=float(rows.ITI.max()),
    )


def audit_one(log, duplicate, path, task, run):
    raw = loadmat(log, simplify_cells=True)
    data = pd.DataFrame(raw["data"])
    if task == "card":
        events(data, tsv(path), run)
    else:
        modeled = read_run(path, task, run)
        check(len(data) == len(modeled), "Wrong number of logged trials")
        for trial, row in zip(raw["data"], modeled, strict=True):
            check(np.array_equal(trial["deckorder"], [1, 2, 3]), "Deck order changed")
            if trial["lapse"]:
                check(row["deck"] is None, "Miss mismatch")
                continue
            check(
                trial["deckchoice"] == row["deck"]
                and str(trial["choice"]) == row["outcome"],
                "Choice mismatch",
            )
            check(
                abs(trial["decisionphase_onset"] - row["choice_onset"]) <= 0.001
                and abs(trial["feedback_onset"] - row["onset"]) <= 0.001,
                "Clock mismatch",
            )
    fields = set(data.columns) | {k for k in raw if not k.startswith("__")}
    same = (
        duplicate.is_file()
        and hashlib.sha256(log.read_bytes()).digest()
        == hashlib.sha256(duplicate.read_bytes()).digest()
    )
    return dict(
        task=task,
        duplicate_match=bool(same),
        fields=sorted(fields),
        cue_fields=sorted(
            k
            for k in fields
            if re.search(
                "colou?r|heart|shape|oval|icon|cue|texture|image|screenshot|rgb",
                k,
                re.I,
            )
        ),
        **clock(data),
    )


def run(behavior, second, original, extension, guessing):
    subjects = [
        (batch, sub)
        for batch in (original, extension)
        for sub in json.loads((batch / "participants.json").read_text())
    ]
    ids = {sub for _, sub in subjects}
    games = set(json.loads((guessing / "participants.json").read_text()))
    check(
        len(subjects) == len(ids) == 21 and len(games) == 19 and games <= ids,
        "Check rosters",
    )
    rows = []
    first = 0
    for batch, sub in subjects:
        bids = batch / "jobs" / sub / "pilot/input"
        num = sub.removeprefix("sub-")
        folder = behavior / num
        scans = []
        for task in TASKS:
            paths = sorted(folder.glob(f"{num}_{task[:3]}feedback_*.mat"))
            order = [int(p.stem.split("_")[-1]) for p in paths]
            check(order in [[1, 3], [2, 4]], "Check alternating runs")
            first += int(task == "affective" and order[0] == 1)
            scans += order
            for i, path in enumerate(paths, 1):
                bids_path = (
                    bids / sub / "func" / f"{sub}_task-{task}_run-{i:02}_events.tsv"
                )
                rows.append(
                    audit_one(path, second / num / path.name, bids_path, task, i)
                )
        check(sorted(scans) == [1, 2, 3, 4], "Check counterbalancing")
        if sub in games:
            for i in (1, 2):
                log = folder / f"{num}_GuessingGame{i}.mat"
                path = (
                    guessing
                    / "jobs"
                    / sub
                    / "pilot/input"
                    / sub
                    / "func"
                    / f"{sub}_task-card_run-{i:02}_events.tsv"
                )
                rows.append(audit_one(log, second / num / log.name, path, "card", i))
    result = dict(points_first=first, letters_first=len(subjects) - first)
    for task, g in pd.DataFrame(rows).groupby("task"):
        result[task] = dict(
            runs=len(g),
            total=int(g.trials.sum()),
            trials=sorted(set(g.trials)),
            responses=int(g.responses.sum()),
            misses=int(g.misses.sum()),
            same_copy=int(g.duplicate_match.sum()),
            cue_fields=sorted(set().union(*g.cue_fields)),
            fields=sorted(set().union(*g.fields)),
            isi=[float(g.min_isi.min()), float(g.max_isi.max())],
            iti=[float(g.min_iti.min()), float(g.max_iti.max())],
            intervals=int(g.usable_intervals.sum()),
            **{
                col: g[col].quantile([0, 0.5, 1]).round(4).tolist()
                for col in ["window_s", "outcome_s"]
            },
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["behavior", "second", "original", "extension", "guessing"]:
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
