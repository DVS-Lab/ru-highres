"""Construct consecutive same-run transitions for the binomial feedback analysis."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from archive_bins import programmed
from feedback import TASKS, check, trials


def transitions(raw, person, first, imaging):
    raw = raw.sort_values(["run", "trial"])
    nxt = raw.groupby("run").shift(-1)
    eligible = raw.deck.notna() & nxt.deck.notna() & (nxt.trial == raw.trial + 1)
    check(raw.stay_next.notna().equals(eligible), "Check transition denominator")
    rows = raw.loc[eligible].copy()
    check(
        (rows.stay_next == (rows.deck == nxt.loc[eligible, "deck"])).all(),
        "Wrong direction",
    )
    rows["programmed"] = [
        programmed(r.deck, r.outcome) if r.task == "informative" else int(r.outcome)
        for r in rows.itertuples()
    ]
    rows["previous"] = np.where(
        raw.groupby("run").deck.shift().loc[eligible].isna(),
        "start",
        np.where(rows.legacy_repeat, "repeat", "switch"),
    )
    cols = [
        "task",
        "run",
        "trial",
        "deck",
        "outcome",
        "rt",
        "exposure",
        "previous",
        "legacy_level",
        "programmed",
        "stay_next",
    ]
    check(rows[cols].notna().all().all(), "Missing covariate")
    return rows[cols].assign(
        person=person, points_first=int(first), imaging=int(imaging)
    )


def run(project, behavior, output):
    frames = []
    for f in sorted((project / "EVfiles").glob("sub-*")):
        if not (f / "quartile_subj_run1.tsv").is_file():
            continue
        logs = behavior / f.name.removeprefix("sub-")
        order = {
            t: sorted(
                int(p.stem.split("_")[-1])
                for p in logs.glob(f"{logs.name}_{t[:3]}feedback_*.mat")
            )
            for t in TASKS
        }
        check(sorted(order.values()) == [[1, 3], [2, 4]], "Check task sequence")
        for task in TASKS:
            raw = trials(f, task, archive=True)
            frames.append(
                transitions(
                    raw,
                    f.name,
                    order["affective"][0] == 1,
                    (project / "derivatives/fsl" / f.name).is_dir(),
                )
            )
    data = pd.concat(frames, ignore_index=True)
    for frame, n, counts in [
        (data, 21, [1535, 1508]),
        (data[data.imaging == 1], 19, [1395, 1367]),
    ]:
        check(
            frame.groupby(["person", "task", "run"]).ngroups == 4 * n
            and frame.person.nunique() == n
            and frame.groupby("task").size().tolist() == counts,
            "Cohort or transition mismatch",
        )
    data.to_csv(output, sep="\t", index=False, mode="x")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "behavior", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
