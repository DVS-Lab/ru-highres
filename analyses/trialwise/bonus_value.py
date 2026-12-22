"""One-step decision value for the twelve equally weighted bonus questions."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from choices import score
from feedback import TASKS, check, trials

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pupil"))
from evidence import LETTERS, comparisons  # noqa: E402


def accuracy(p):
    """Posterior probability correct when choosing the more likely answer."""
    return np.maximum(p, 1 - p).mean(axis=-1)


def possible(counts, deck):
    alternatives = []
    for k in range(4):
        after = counts.copy()
        after[deck, k] += 1
        alternatives.append(comparisons(after))
    return np.stack(alternatives)


def expected_gain(counts):
    """Expected gain before sampling each deck, in accuracy percentage points."""
    before = accuracy(comparisons(counts))
    predictive = counts / counts.sum(axis=1, keepdims=True)
    after = np.stack([accuracy(possible(counts, j)) for j in range(3)])
    gain = 100 * ((predictive * after).sum(axis=1) - before)
    check(gain.min() >= -1e-8, "Invalid negative expected value")
    return np.where(np.abs(gain) < 1e-10, 0.0, gain)


def bonus_values(rows):
    counts = np.ones((3, 4), dtype=int)
    results = []
    for row in rows.itertuples():
        check(row.deck in (1, 2, 3) and row.outcome in tuple(LETTERS), "Invalid draw")
        j, k = int(row.deck) - 1, LETTERS.index(row.outcome)
        prior = comparisons(counts)
        post = possible(counts, j)
        np.testing.assert_allclose(counts[j] @ post / counts[j].sum(), prior, atol=1e-9)
        changes = 100 * (accuracy(post) - accuracy(prior))
        expected = counts[j] @ changes / counts[j].sum()
        check(expected >= -1e-8, "Invalid EVSI")
        results.append(
            (
                0.0 if abs(expected) < 1e-10 else expected,
                changes[k],
                100 * np.abs(post[k] - prior).mean(),
            )
        )
        counts[j, k] += 1
    return pd.DataFrame(results, index=rows.index, columns=["evsi_pp", "change_pp", "shift_pp"])


def history_controls(rows):
    """Flexible exposure and recent choices, using only history available at choice."""
    counts = np.zeros(3, dtype=int)
    past = []
    controls = []
    for row in rows.itertuples():
        if row.trial == 1:
            past = []
        if pd.notna(row.deck):
            recent = np.stack(
                [np.array(past[-i]) if len(past) >= i else np.zeros(3) for i in range(2, 6)], axis=1
            )
            exposure = np.eye(11)[np.minimum(counts, 10)]
            local = np.sum([np.zeros(3), *past], axis=0)
            controls.append(np.column_stack([recent, exposure, local]))
            chosen = np.eye(3, dtype=int)[int(row.deck) - 1]
            counts += chosen
            past.append(chosen)
        else:
            past.append(np.zeros(3))
    return np.stack(controls)


def behavior(project, logs):
    from responses import describe
    from sampling import design, evaluate, verify

    folders = sorted(
        p for p in (project / "EVfiles").glob("sub-*") if (p / "quartile_subj_run1.tsv").is_file()
    )
    check(len(folders) == 21, "Unexpected behavioral sample")
    output = {}
    order = {}
    for task in TASKS:
        draws, samples, extended, sequence = [], [], [], []
        for i, folder in enumerate(folders):
            rows = trials(folder, task, archive=True)
            sequence.append(verify(logs / folder.name.removeprefix("sub-"), task, rows))
            x, y = design(rows, task, utility=expected_gain)
            samples.append((x, y))
            extended.append(
                (np.concatenate([x[:, :, :-2], history_controls(rows), x[:, :, -2:]], axis=2), y)
            )
            if task == "informative":
                hits = rows.dropna(subset=["outcome"])
                rows = rows.join(bonus_values(hits))
            draws.append(rows.assign(person=i))
        order[task] = np.array(sequence)
        df = pd.concat(draws, ignore_index=True)
        extra = ["shift_pp", "change_pp", "evsi_pp"] if task == "informative" else []
        output[task] = score(df, task, extra=extra)
        differences = []
        for x, chosen in samples:
            value = x[:, :, -1]
            # Mean of the two alternatives excludes the chosen deck.
            selected = value[np.arange(len(chosen)), chosen]
            differences.append(float(np.mean(selected - (value.sum(axis=1) - selected) / 2)))
        output[task]["chosen_minus_alternatives_pp"] = describe(differences)
        for key, data in [("deck_evsi", samples), ("history_evsi", extended)]:
            result, gain = evaluate(data)
            result["with_evsi"] = result.pop("with_shift")
            result["gain_by_index"] = gain.tolist()
            output[task][key] = result
    check(np.all(order["affective"] + order["informative"] == 3), "Invalid order")
    for key in ["deck_evsi", "history_evsi"]:
        diff = np.subtract(
            output["informative"][key]["gain_by_index"], output["affective"][key]["gain_by_index"]
        )
        output[key + "_paired"] = describe(diff)
    return output


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "logs", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = behavior(args.project, args.logs)
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
