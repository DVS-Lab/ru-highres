"""Join verified feedback and eye epochs without renumbering missed trials."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evidence import score_letters

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trialwise"))
from feedback import check, trials  # noqa: E402


def history(folder, task):
    rows = trials(folder, task).dropna(subset=["outcome"]).reset_index(drop=True)
    if task == "informative":
        rows["shift_pp"] = score_letters(rows)
        rows["shift_prior2"] = score_letters(rows, 2)
    return rows


def match(rows, other):
    keys = ["run", "trial"]
    merged = rows.merge(other, on=keys, validate="one_to_one", suffixes=("", "_other"))
    check(len(rows) == len(merged) == len(other), "Missing or extra feedback")
    for col in ["deck", "outcome"]:
        check(merged[col].eq(merged[col + "_other"]).all(), "Feedback identity mismatch")
    for col in ["onset", "choice_onset"]:
        check(
            np.allclose(merged[col], merged[col + "_other"], rtol=0, atol=0.001),
            "Event timing mismatch",
        )
    return merged.drop(columns=[c for c in merged if c.endswith("_other")])


def pair(rows, folder, key):
    person, tag, r = key.split("_")
    run = int(r)
    events = rows[rows.run == run]
    check(len(events) > 0 and events.task.str[:3].eq(tag).all(), "Task mismatch")
    eye = pd.read_csv(folder / (key + ".tsv"), sep="\t", dtype={"outcome": str})
    eye = eye.rename(columns={"feedback": "onset", "choice": "choice_onset"}).assign(run=run)
    data = match(events, eye)
    check(
        data.run_screen.eq(True).all() and data.relative_clock_candidate.eq(True).all(),
        "Failed run",
    )
    valid = (data.baseline_fraction >= 0.7) & (data.post_fraction >= 0.7)
    check(valid.equals(data.usable) and valid.sum() >= 20, "Review eye screen")
    check((data.loc[valid, ["baseline", "post"]] > 0).all().all(), "Nonpositive pupil size")
    data["pupil"] = 100 * (data.post / data.baseline - 1)
    data["latency"] = data.response - data.choice_onset
    check((data.latency > 0).all() and (data.response < data.onset).all(), "Check response timing")
    return data.assign(person=person)
