"""Describe cross-task ROI sensitivity to coverage and motion without changing inclusion."""

import argparse
import json
import os
from pathlib import Path
import time

import pandas as pd

from cross_task import ACT, DIRECTIONS, ICT, INFO, KEYS
from estimates import roi_policy
from feat_queue import save_table
from feedback import check


def screening(batch, subjects):
    records = []
    for sub in subjects:
        policy = roi_policy(batch / "jobs" / sub)
        runs = json.loads((batch / "first-level/results" / sub / "qc.json").read_text())["runs"]
        check(
            set(runs) == {f"{task}_{i}" for task in (ACT, ICT) for i in (1, 2)},
            "Incomplete motion records",
        )
        peak = max(row["frames_over_half_mm"] for row in runs.values())
        check(0 <= peak <= 326, "Bad motion count")
        records.append(
            dict(
                subject=sub,
                all_regions=not policy["excluded"],
                max_frames_over_half_mm=peak,
                lower_motion=peak / 326 <= 0.20,
                first_task=ACT if runs["affective_1"]["scan"] == 1 else ICT,
            )
        )
    return pd.DataFrame(records)


def sensitivity(scores, screen):
    keys = ["subject", *KEYS]
    check(not scores.duplicated(keys).any(), "Duplicate subject-level scores")
    frame = scores.merge(screen, on="subject", how="left", validate="many_to_one")
    check(frame.notna().all().all(), "Missing scores or QC")
    summaries = []
    for label, keep in [
        ("available", frame.subject.notna()),
        ("all_regions", frame.all_regions),
        ("lower_motion", frame.lower_motion),
    ]:
        subset = frame.loc[keep]
        table = subset.groupby(KEYS).agg(
            n=("subject", "size"), mean_r=("r", "mean"), mean_auc=("auc", "mean")
        )
        summaries.append(table.reset_index().assign(sample=label))
    return pd.concat(summaries, ignore_index=True)


def report(batch, root, until):
    subjects = json.loads((batch / "participants.json").read_text())
    screen = screening(batch, subjects)
    save_table(root / "motion.tsv", screen)
    path = root / "roi_subjects.tsv"
    deadline = time.monotonic() + 96 * 3600
    last = None
    while True:
        final = until is None or until.exists() or time.monotonic() >= deadline
        if path.exists() and (final or path.stat().st_mtime_ns != last):
            last = path.stat().st_mtime_ns
            scores = pd.read_csv(path, sep="\t")
            observed = set(scores.subject)
            check(observed <= set(subjects), "Unknown participant")
            expected = {
                (s, r, src, dst, target)
                for s in observed
                for r in roi_policy(batch / "jobs" / s)["included"]
                for src, dst in DIRECTIONS
                for target in INFO
            }
            check(
                set(scores[["subject", *KEYS]].itertuples(index=False, name=None)) == expected,
                "Unexpected ROI or missing transfer scores",
            )
            save_table(root / "sensitivity.tsv", sensitivity(scores, screen))
            print(time.ctime(), len(observed), "participants", flush=True)
        if final:
            check(path.exists(), "Missing ROI summaries")
            if until is not None:
                check(
                    until.exists()
                    and until.read_text().strip() == "0"
                    and observed == set(subjects),
                    "Incomplete transfer queue",
                )
            return
        time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--until", type=Path, help="Poll until this decoder exit-code file exists")
    report(**vars(parser.parse_args()))
