"""Compare trial models by next-choice prediction in held-out participants."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from feedback import TASKS, check, trials


def score(df, task, extra=()):
    df = df.dropna(subset=["stay_next"]).copy()
    y = df.stay_next.to_numpy(int)
    timing = df.trial / 40
    controls = pd.DataFrame(
        dict(
            trial=timing,
            curve=timing**2,
            run=df.run,
            rt=df.rt,
            previous_repeat=df.legacy_repeat,
            exposure=df.exposure,
        )
    )
    controls = pd.concat([controls, pd.get_dummies(df.deck, prefix="deck")], axis=1)
    if task == "informative":
        controls = pd.concat([controls, pd.get_dummies(df.outcome, prefix="letter")], axis=1)
    candidates = (
        ["points", "rpe", "expected"]
        if task == "affective"
        else ["surprise_bits", "update_bits", "p_prior"]
    )
    models = {"controls": [], **{k: [k] for k in [*candidates, *extra]}}
    if task == "affective":
        models["points_and_expected"] = ["points", "expected"]
    else:
        models["surprise_and_update"] = ["surprise_bits", "update_bits"]
    scores = {k: [] for k in models}
    split = LeaveOneGroupOut()
    for train, test in split.split(controls, y, groups=df.person):
        for name, cols in models.items():
            x = np.column_stack((controls, df[cols])).astype(float)
            check(np.isfinite(x).all(), "Missing trial predictors")
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
            model.fit(x[train], y[train])
            pred = model.predict_proba(x[test])
            scores[name].append(log_loss(y[test], pred, labels=[0, 1]))
    results = {}
    for name, values in scores.items():
        delta = np.array(scores["controls"]) - values
        results[name] = dict(
            mean_log_loss=float(np.mean(values)),
            gain=float(delta.mean()),
            participants_improved=int((delta > 0).sum()),
        )
    # Describe identification, independent of model accuracy.
    corr = df[["points", "rpe"] if task == "affective" else ["surprise_bits", "update_bits"]].corr()
    return dict(
        pairs=len(df), people=df.person.nunique(), target_r=float(corr.iloc[0, 1]), scores=results
    )


def compare(project):
    folders = sorted((project / "EVfiles").glob("sub-*"))
    folders = [f for f in folders if (f / "quartile_subj_run1.tsv").is_file()]
    check(len(folders) == 21, "Unexpected behavioral sample")
    result = {}
    for task in TASKS:
        df = pd.concat(
            [
                trials(folder, task, archive=True).assign(person=i)
                for i, folder in enumerate(folders)
            ],
            ignore_index=True,
        )
        result[task] = score(df, task)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.dumps(compare(args.project), indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        print(report, file=stream)
    print(report)
