"""Check completed FILM refits and compare matched transfer scores under both QC rules."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from feat_queue import save_table
from feedback import TASKS, check
from feedback_sensitivity import film_inputs, summaries, transfer
from film_motion import checked
from manuscript_stats import tsv
from regional import film_trials

SCORES = ["programmed", "shift_pp", "programmed_minus_shift"]
KEY = ["subject", "train", "roi"]


def analyze(batch, root, sub, expanded):
    old, masks, events, _ = film_inputs(batch, sub)
    data = old
    if expanded:
        data = {}
        for task in TASKS:
            rows = pd.concat([events[task, i] for i in (1, 2)])
            runs = film_trials(root / sub, task, rows, old[task, 1].shape[1])
            for i, (_, values) in enumerate(runs, 1):
                rel = Path(sub) / f"{task}_{i}.feat"
                info = checked(root / rel, (sub, task, i))
                before = checked(batch / "feat-lsa" / rel, (sub, task, i))
                check(
                    info["realignment_terms"] == 24
                    and info["dof"] == before["dof"] - 18
                    and all(
                        info[k] == before[k]
                        for k in ["scan", "trials", "mask", "voxels_roi", "fsl"]
                    ),
                    "Expanded fit mismatch",
                )
                data[task, i] = values
    scores, _ = transfer(data, masks, events, False)
    return pd.DataFrame(scores).assign(subject=sub)[KEY + SCORES]


def paired(baseline, expanded):
    a = baseline.set_index(KEY, verify_integrity=True).sort_index()[SCORES]
    b = expanded.set_index(KEY, verify_integrity=True).sort_index()[SCORES]
    check(a.index.equals(b.index), "Participant, direction or ROI mismatch")
    return pd.concat(
        [
            baseline.assign(model="standard"),
            expanded.assign(model="motion24"),
            (b - a).reset_index().assign(model="motion24_minus_standard"),
        ],
        ignore_index=True,
    )


def summarize(frame, motion):
    table = summaries(frame, {k: SCORES for k in frame.model.unique()}, motion)
    return table.sort_values(["metric", "sample", "train", "roi", "model"])


def run(batch, root, reference, out, watch):
    motion = tsv(batch / "cross-task/motion.tsv")
    subjects = sorted(json.loads((batch / "participants.json").read_text()))
    check(
        len(subjects) == 19
        and sorted(motion.subject) == subjects
        and motion.subject.is_unique
        and (motion.lower_motion == (motion.max_frames_over_half_mm / 326 <= 0.2)).all()
        and motion.lower_motion.sum() == 17,
        "Check motion cohort",
    )
    out.mkdir(exist_ok=True, mode=0o700)
    expected = tsv(reference).query("model=='standard'").set_index(KEY).sort_index()
    baseline = pd.concat(
        [analyze(batch, root, s, False) for s in subjects], ignore_index=True
    )
    observed = baseline.set_index(KEY).sort_index()
    check(observed.index.equals(expected.index), "Changed transfer sample")
    np.testing.assert_allclose(observed[SCORES], expected[SCORES], rtol=0, atol=1e-6)
    save_table(
        out / "baseline.tsv", summarize(baseline.assign(model="standard"), motion)
    )
    print("Verified original transfer in both samples", flush=True)
    expanded = {}
    deadline = time.monotonic() + 72 * 3600
    while True:
        for sub in subjects:
            if sub in expanded or not all(
                (root / sub / f"{task}_{r}.feat/checked.json").is_file()
                for task in TASKS
                for r in (1, 2)
            ):
                continue
            scores = analyze(batch, root, sub, True)
            save_table(out / f"{sub}.tsv", scores)
            expanded[sub] = scores
            print(sub, "four fits scored", len(expanded), flush=True)
        if len(expanded) == len(subjects):
            frame = paired(baseline, pd.concat(expanded.values(), ignore_index=True))
            table = summarize(frame, motion)
            save_table(out / "participants.tsv", frame)
            save_table(out / "summary.tsv", table)
            print(
                table.query(
                    "roi=='ventral' & metric=='programmed_minus_shift' & train=='both'"
                ).to_string(index=False)
            )
            return
        if not watch:
            return
        status = json.loads((root / "status.json").read_text())
        check(
            not status["failed"] and time.monotonic() < deadline, "Inspect FILM queue"
        )
        time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "root", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--watch", action="store_true")
    run(**vars(parser.parse_args()))
