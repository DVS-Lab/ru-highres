"""Does expected evidence change predict which deck is sampled next?"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax
from scipy.io import loadmat

from evidence import comparisons
from paired import check
from feedback import TASKS, trials
from responses import describe


def expected_shift(counts):
    """Average prospective absolute shift over each deck's possible outcomes."""
    current = comparisons(counts)
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    shifts = np.empty_like(probabilities)
    for j, k in np.ndindex(counts.shape):
        updated = counts.copy()
        updated[j, k] += 1
        shifts[j, k] = 100 * np.abs(comparisons(updated) - current).mean()
    return (shifts * probabilities).sum(axis=1)


def design(rows, task, utility=expected_shift):
    counts = np.ones((3, 4), dtype=int)
    features = []
    choices = []
    last = None
    for event in rows.itertuples():
        if event.trial == 1 or np.isnan(event.deck):
            last = None
        if np.isnan(event.deck):
            continue
        # No current or future outcome is available when predicting this choice.
        p = counts / counts.sum(axis=1, keepdims=True)
        exposure = counts.sum(axis=1) - 4
        repeat = np.array([int(j == last) for j in range(3)])
        entropy = -(p * np.log2(p)).sum(axis=1)
        value = p @ np.arange(1, 5) if task == "affective" else np.zeros(3)
        features.append(
            np.column_stack(
                [
                    np.eye(3),
                    repeat,
                    exposure,
                    np.log1p(exposure),
                    1 / (4 + exposure),
                    value,
                    entropy,
                    utility(counts),
                ]
            )
        )
        chosen = int(event.deck) - 1
        choices.append(chosen)
        counts[chosen, TASKS[task].index(event.outcome)] += 1
        last = chosen
    return np.stack(features), np.asarray(choices)


def loss(train, y, test, z):
    """Conditional logit with a fixed unit L2 penalty, trained on other people."""
    scale = train.std(axis=(0, 1))
    scale[scale < 1e-10] = 1
    x = train / scale

    def objective(beta):
        lp = log_softmax(x @ beta, axis=1)
        delta = np.exp(lp)
        delta[np.arange(len(y)), y] -= 1
        return (
            -lp[np.arange(len(y)), y].sum() + 0.5 * beta @ beta,
            np.einsum("nd,ndk->k", delta, x) + beta,
        )

    result = minimize(
        objective,
        np.zeros(x.shape[2]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-11},
    )
    check(result.success, "Choice model failed to converge")
    prediction = log_softmax((test / scale) @ result.x, axis=1)
    return float(-prediction[np.arange(len(z)), z].mean()), float(result.x[-1])


def evaluate(samples):
    # Center alternatives within choice; only utility differences are identifiable.
    x = np.concatenate([v[0] for v in samples])
    x -= x.mean(axis=1, keepdims=True)
    y = np.concatenate([v[1] for v in samples])
    person = np.repeat(np.arange(len(samples)), [len(v[1]) for v in samples])
    results = []
    for i in range(len(samples)):
        test = person == i
        fits = []
        for features in [x[:, :, :-2], x[:, :, :-1], x]:
            fits.append(loss(features[~test], y[~test], features[test], y[test]))
        results.append([fits[0][0], fits[1][0], fits[2][0], fits[2][1]])
    initial, entropy, full, coef = np.array(results).T
    gain = entropy - full
    return dict(
        choices=len(y),
        controls=initial.mean(),
        with_entropy=entropy.mean(),
        with_shift=full.mean(),
        increment=describe(gain),
        mean_training_coefficient=coef.mean(),
    ), gain


def verify(folder, task, rows):
    files = sorted(folder.glob(f"{folder.name}_{task[:3]}feedback_*.mat"))
    order = [int(f.stem.split("_")[-1]) for f in files]
    check(order in ([1, 3], [2, 4]), "Expected alternating scan ordinals")
    for run, path in enumerate(files, 1):
        raw = loadmat(path, simplify_cells=True)["data"]
        for orig, row in zip(raw, rows[rows.run == run].itertuples(), strict=True):
            if np.isnan(row.deck):
                check(not orig["deckchoice"], "Miss mismatch")
            else:
                check(
                    orig["deckchoice"] == row.deck
                    and str(orig["choice"]) == row.outcome
                    and abs(orig["feedback_onset"] - row.onset) <= 0.001,
                    "Check archive linkage",
                )
    return order[0]


def analyze(project, behavior):
    folders = sorted(
        f for f in (project / "EVfiles").glob("sub-*") if (f / "quartile_subj_run1.tsv").is_file()
    )
    check(len(folders) == 21, "Review behavioral cohort")
    output = {}
    gains = {}
    order = {}
    for task in TASKS:
        samples = []
        sequence = []
        for folder in folders:
            rows = trials(folder, task, archive=True)
            sequence.append(verify(behavior / folder.name.removeprefix("sub-"), task, rows))
            samples.append(design(rows, task))
        order[task] = np.array(sequence)
        output[task], gains[task] = evaluate(samples)
    check((order["informative"] + order["affective"] == 3).all(), "Task sequence conflict")
    paired = gains["informative"] - gains["affective"]
    output["paired_increment"] = describe(paired)
    for task in TASKS:
        output[task + "_first"] = describe(paired[order[task] == 1])
    return output


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("project", "behavior", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = analyze(args.project, args.behavior)
    with args.output.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
