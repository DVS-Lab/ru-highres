"""Does prospective bonus value beat a fixed-choice, shuffled-feedback comparison?"""

import argparse
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np

from bonus_value import expected_gain
from evidence import superiority
from feedback import TASKS, check, trials


def values(counts):
    """Batch EVSI via beta marginals; deck totals fixed across permutations."""
    gain = np.zeros(counts.shape[:2])
    totals = counts.sum(axis=-1)
    check(np.all(totals == totals[0]), "Deck sequence changed")
    for j, h in combinations(range(3), 2):
        n, m = map(int, totals[0, [j, h]])
        # Each question has two update cases: letter hit versus any other draw.
        codes, index = np.unique((m * counts[:, j] + counts[:, h]).ravel(), return_inverse=True)
        updates = []
        for code in codes:
            a, c = divmod(int(code), m)
            b, d = n - a, m - c
            p = superiority(a, b, c, d)
            base = abs(p - 0.5)
            left = (
                a * abs(superiority(a + 1, b, c, d) - 0.5)
                + b * abs(superiority(a, b + 1, c, d) - 0.5)
            ) / n
            right = (
                c * abs(superiority(a, b, c + 1, d) - 0.5)
                + d * abs(superiority(a, b, c, d + 1) - 0.5)
            ) / m
            updates.append((left - base, right - base))
        delta = np.array(updates)[index].reshape(len(counts), 4, 2)
        gain[:, [j, h]] += delta.sum(axis=1)
    return gain * (100 / 12)


def replay(rows, task, rng, n):
    hits = rows.dropna(subset=["outcome"]).reset_index(drop=True)
    draws = np.tile([TASKS[task].index(c) for c in hits.outcome], (n + 1, 1))
    for ix in hits.groupby(["run", "deck"]).indices.values():
        draws[1:, ix] = rng.permuted(draws[1:, ix], axis=1)
    counts = np.ones((n + 1, 3, 4), int)
    result = []
    for i, deck in enumerate(hits.deck.to_numpy(int) - 1):
        estimates = values(counts)
        np.testing.assert_allclose(estimates[0], expected_gain(counts[0]), atol=1e-8)
        result.append(1.5 * (estimates[:, deck] - estimates.mean(axis=1)))
        counts[np.arange(n + 1), deck, draws[:, i]] += 1
    check(np.all(counts == counts[0]), "Changed deck totals")
    return np.mean(result, axis=0)


def analyze(project, reference):
    rng = np.random.default_rng(2212)
    folders = sorted(
        f for f in (project / "EVfiles").glob("sub-*") if (f / "quartile_subj_run1.tsv").is_file()
    )
    check(len(folders) == 21, "Check behavioral cohort")
    report = {}
    for task in TASKS:
        data = np.stack([replay(trials(f, task, archive=True), task, rng, 999) for f in folders])
        means = data.mean(axis=0)
        np.testing.assert_allclose(
            means[0], reference[task]["chosen_minus_alternatives_pp"]["mean"], atol=1e-8
        )
        report[task] = dict(
            observed=means[0],
            shuffled=means[1:].mean(),
            interval=np.percentile(means[1:], [2.5, 97.5]).tolist(),
            raw_negative=int(sum(data[:, 0] < -1e-10)),
            below_replay=int(sum(data[:, 0] < data[:, 1:].mean(axis=1))),
            observed_by_person=data[:, 0].tolist(),
            replay_by_person=data[:, 1:].mean(axis=1).tolist(),
        )
    return report


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "reference", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = analyze(args.project, json.loads(args.reference.read_text()))
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
