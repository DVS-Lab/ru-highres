"""Score all feedback before matching belief shifts to consecutive choices."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from feat_queue import save_table
from feedback import TASKS, check, trials

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pupil"))
from evidence import LETTERS, score_letters  # noqa: E402

KEY = ["person", "task", "run", "trial"]


def shifts(raw, person, task):
    hits = raw.sort_values(["run", "trial"]).dropna(subset=["outcome"]).copy()
    check(
        (hits.task == task).all() and not hits.duplicated(["run", "trial"]).any(),
        "Expected one ordered task per participant",
    )
    # Point categories form a matched learning control, not actual bonus questions.
    codes = dict(zip(TASKS[task], LETTERS, strict=True))
    hits["shift_pp"] = score_letters(hits.assign(outcome=hits.outcome.map(codes)))
    return hits.assign(person=person)[
        KEY + ["deck", "outcome", "exposure", "stay_next", "shift_pp"]
    ]


def match(draws, events):
    left = (
        draws.dropna(subset=["stay_next"])
        .set_index(KEY, verify_integrity=True)
        .sort_index()
    )
    right = events.set_index(KEY, verify_integrity=True).sort_index()
    check(left.index.equals(right.index), "Transition sample changed")
    for col in ("deck", "outcome", "exposure", "stay_next"):
        check(np.array_equal(left[col], right[col]), f"Transition mismatch: {col}")
    return right.join(left.shift_pp).reset_index()


def run(project, transitions, out):
    events = pd.read_csv(transitions, sep="\t", dtype={"outcome": str})
    draws = pd.concat(
        [
            shifts(
                trials(project / "EVfiles" / person, task, archive=True), person, task
            )
            for person in sorted(events.person.unique())
            for task in TASKS
        ],
        ignore_index=True,
    )
    paired = match(draws, events)
    out.mkdir(mode=0o700, exist_ok=True)
    save_table(out / "draws.tsv", draws)
    save_table(out / "transitions.tsv", paired)
    print(draws.groupby("task").shift_pp.describe())
    print(paired.groupby("task").shift_pp.describe())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "transitions", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
