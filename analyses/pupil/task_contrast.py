"""Paired checks of task structure and subsequent behavior, independent of tracking."""

import argparse
import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from evidence import score_letters
from paired import check
from feedback import TASKS, trials
from responses import describe
from sampling import verify


def transfer(rows, task):
    """Freeze run-one forecasts. Score actual versus relabeled decks on run two."""
    first = rows[rows.run == 1]
    test = rows[rows.run == 2]
    check(len(first) > 0 and len(test) > 0, "Missing run")
    counts = np.zeros((3, 4))
    outcomes = TASKS[task]
    for v in first.itertuples():
        counts[int(v.deck) - 1, outcomes.index(v.outcome)] += 1
    decks = test.deck.to_numpy(int) - 1
    y = np.array([outcomes.index(k) for k in test.outcome])
    probability = (counts + 1) / (counts.sum(axis=1, keepdims=True) + 4)
    pooled = (counts.sum(axis=0) + 1) / (counts.sum() + 4)
    # Average all six assignments (including the true one), keeping choices fixed.
    losses = [
        -np.log2(probability[np.array(order)[decks], y]).mean() for order in permutations(range(3))
    ]
    return dict(
        identity_gain=np.mean(losses) - losses[0],
        over_pool=-np.log2(pooled[y]).mean() - losses[0],
    )


def persistence(rows, task):
    """Within-person percentage-point slopes on immediately consecutive decisions."""
    data = rows.copy()
    data["magnitude"] = data.points if task == "affective" else score_letters(data)
    d = data.dropna(subset=["stay_next"])
    x = d.magnitude
    z = (x - x.mean()) / x.std()
    order = d.trial / 40
    controls = [np.ones(len(d)), d.run, order, order**2, d.exposure, d.rt, d.legacy_repeat]
    controls.extend(pd.get_dummies(d.deck, drop_first=True).to_numpy().T)
    with_identity = controls.copy()
    if task == "informative":
        with_identity.extend(pd.get_dummies(d.outcome, drop_first=True).to_numpy().T)

    def slope(covariates):
        nuisance = np.column_stack(covariates)
        design = np.column_stack([nuisance, z])
        check(np.isfinite(design).all(), "Nonfinite predictors")
        beta, _, rank, _ = np.linalg.lstsq(design, 100 * d.stay_next.to_numpy(), rcond=None)
        check(rank > np.linalg.matrix_rank(nuisance) and len(d) > rank, "Unidentified magnitude")
        return beta[-1]

    return dict(
        slope=slope(controls),
        letter_control=slope(with_identity),
        flexible_exposure=slope([*controls, np.log1p(d.exposure), 1 / (4 + d.exposure)]),
        unadjusted=slope([np.ones(len(d))]),
    )


def summarize(data):
    estimates = {}
    for k in [
        "identity_gain",
        "over_pool",
        "slope",
        "unadjusted",
        "letter_control",
        "flexible_exposure",
    ]:
        pivot = data.pivot(index="person", columns="task", values=k)
        check(pivot.notna().all().all(), "Incomplete pairing")
        diff = pivot.informative - pivot.affective
        estimates[k] = {task: describe(pivot[task]) for task in TASKS}
        estimates[k]["letters_minus_points"] = describe(diff)
        first = data[data.ordinal == 1].set_index("person").task
        for task in TASKS:
            estimates[k][task + "_first"] = describe(diff.loc[first[first == task].index])
    return estimates


def analyze(project, behavior):
    folders = sorted(
        f for f in (project / "EVfiles").glob("sub-*") if (f / "quartile_subj_run1.tsv").is_file()
    )
    check(len(folders) == 21, "Check behavioral cohort")
    records = []
    for folder in folders:
        for task in TASKS:
            raw = trials(folder, task, archive=True)
            ordinal = verify(behavior / folder.name.removeprefix("sub-"), task, raw)
            rows = raw.dropna(subset=["outcome"])
            records.append(
                dict(
                    person=folder.name,
                    task=task,
                    ordinal=ordinal,
                    imaging=(project / "derivatives/fsl" / folder.name).is_dir(),
                    **transfer(rows, task),
                    **persistence(rows, task),
                )
            )
    data = pd.DataFrame(records)
    check(data.groupby("person").ordinal.sum().eq(3).all(), "Invalid counterbalancing")
    check(data.imaging.sum() == 38, "Check imaging cohort")
    return dict(behavior=summarize(data), imaging=summarize(data[data.imaging]))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "behavior", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = analyze(args.project, args.behavior)
    with args.output.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
