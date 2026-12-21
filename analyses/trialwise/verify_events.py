"""Check the modeled cohort against original task logs before interpreting results."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from feedback import TASKS, check, trials


def verify(project, bids, behavior):
    models = sorted((project / "derivatives/fsl").glob("sub-*"))
    check(len(models) == 19, "Recheck imaging cohort")
    counts = Counter()
    for model in models:
        folder = behavior / model.name.removeprefix("sub-")
        for task in TASKS:
            tag = task[:3]
            paths = sorted(folder.glob(f"{folder.name}_{tag}feedback_*.mat"))
            check(len(paths) == 2, "Expected two original logs per task")
            table = trials(bids / model.name, task)
            for run, path in enumerate(paths, 1):
                data = loadmat(path, simplify_cells=True)["data"]
                rows = table[table.run == run]
                check(len(data) == len(rows) == 40, "Trial count mismatch")
                for trial, row in zip(data, rows.itertuples(), strict=True):
                    check(np.array_equal(trial["deckorder"], [1, 2, 3]), "Check deck order")
                    if not trial["deckchoice"]:
                        check(np.isnan(row.deck), "Miss mismatch")
                        counts["misses"] += 1
                        continue
                    check(
                        trial["deckchoice"] == row.deck and str(trial["choice"]) == row.outcome,
                        "Deck or feedback mismatch",
                    )
                    check(abs(trial["feedback_onset"] - row.onset) <= 0.001, "Timing mismatch")
                    counts["feedback"] += 1
                feats = list(model.glob(f"L1_task-{tag}_model-02_run-{run:02d}_trial-*.feat"))
                check(len(feats) == rows.onset.count(), "Recheck archived trial-model inventory")
                counts["runs"] += 1
                counts["trial_directories"] += len(feats)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "bids", "behavior"):
        parser.add_argument(arg, type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
