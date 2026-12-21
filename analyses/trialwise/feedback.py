"""Join feedback to choices, reconstruct historical bins and score online beliefs."""

import argparse
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import digamma

TASKS = {"affective": "1234", "informative": "DKXZ"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_run(path, task, run):
    events = pd.read_csv(path, sep="\t").sort_values("onset")
    rows = []
    pending = None
    end = 0
    for event in events.itertuples():
        label = event.trial_type
        check(event.onset >= end and event.duration > 0, "Overlapping or invalid events")
        end = event.onset + event.duration
        check(end <= 652, "Event outside run")
        if label == "missed_trial" or label.startswith("choice_deck_"):
            check(pending is None, "Choice without feedback")
            row = dict(
                task=task,
                run=run,
                trial=len(rows) + 1,
                choice_onset=event.onset,
                choice_duration=event.duration,
                deck=None,
                outcome=None,
            )
            rows.append(row)
            if label != "missed_trial":
                deck = int(label.removeprefix("choice_deck_"))
                check(deck in (1, 2, 3), "Unknown deck")
                row.update(deck=deck, rt=event.response_time)
                pending = row
        else:
            check(
                pending is not None and label in {"feedback_" + k for k in TASKS[task]},
                "Unpaired or unknown feedback",
            )
            check(np.isclose(event.duration, 1), "Check feedback duration")
            pending.update(outcome=label[-1], onset=event.onset, duration=event.duration)
            pending = None
    check(pending is None and len(rows) == 40, "Expected 40 decisions or misses")
    return rows


def beliefs(counts, outcomes, outcome):
    """Dirichlet(1,...,1), conditional on the chosen deck, before this draw."""
    alpha = np.array([1 + counts[k] for k in outcomes])
    total = alpha.sum()
    index = outcomes.index(outcome)
    probability = alpha[index] / total
    # Exact KL(Dir(alpha + one_hot(outcome)) || Dir(alpha)), in bits.
    gain = (digamma(alpha[index] + 1) - digamma(total + 1) - math.log(probability)) / math.log(2)
    fields = dict(
        p_prior=probability,
        surprise_bits=-math.log2(probability),
        update_bits=gain,
        exposure=int(total - len(alpha)),
    )
    if outcomes.isdigit():
        expected = np.dot(alpha, list(map(int, outcomes))) / total
        fields.update(points=int(outcome), expected=expected, rpe=int(outcome) - expected)
    return fields


def annotate(runs, task):
    history = defaultdict(Counter)
    carry = {}
    for rows in runs:
        frequency = {}
        previous = None
        observed = []
        for i, row in enumerate(rows):
            deck, y = row["deck"], row["outcome"]
            if deck is None:
                continue
            key = deck, y
            row.update(beliefs(history[deck], TASKS[task], y))
            history[deck][y] += 1
            # Old notebooks skipped misses and paired feedback with an earlier transition.
            row["legacy_repeat"] = int(deck == previous)
            previous = deck
            if i + 1 < len(rows) and rows[i + 1]["deck"] is not None:
                row["stay_next"] = int(rows[i + 1]["deck"] == deck)
            frequency[key] = frequency[key] + 1 if key in frequency else carry.get(key, 1)
            observed.append((row, key, frequency[key]))
        check(len(observed) > 0, "No feedback")
        # Each count was repeated on the choice and feedback rows before ranking.
        ranks = stats.rankdata(np.repeat([v for _, _, v in observed], 2))
        for (row, key, _), rank in zip(observed, ranks[::2], strict=True):
            if task == "informative":
                carry[key] = math.ceil(4 * rank / len(ranks))
                row["legacy_level"] = carry[key]
            else:
                row["legacy_level"] = row["points"]
    return pd.DataFrame([row for run in runs for row in run])


def trials(folder, task, archive=False):
    runs = []
    for run in (1, 2):
        tag = task[:3] if archive else task
        path = folder / "func" / f"{folder.name}_task-{tag}_run-{run:02d}_events.tsv"
        runs.append(read_run(path, task, run))
    df = annotate(runs, task)
    if archive and task == "informative":
        for run in (1, 2):
            old = pd.read_csv(folder / f"quartile_subj_run{run}.tsv", sep="\t")
            fb = old[old.trial_type.str.startswith("feedback_")].sort_values("onset")
            known = df[(df.run == run) & df.outcome.notna()]
            check(
                np.array_equal(fb.trial_type.str[-1].astype(int), known.legacy_level)
                and np.allclose(fb.onset, known.onset, rtol=0, atol=0.001),
                "Reconstructed bins disagree with archived feedback",
            )
    return df


def evaluate(df, task):
    answered = df.dropna(subset=["outcome"])
    # Match archived analyses first, including their different task/run selections.
    original = answered[answered.run == 1] if task == "affective" else answered
    groups = original.groupby("legacy_level")
    if task == "affective":
        result = stats.f_oneway(*(g.legacy_repeat for _, g in groups))
        f, p = result.statistic, result.pvalue
    else:
        r, p = stats.pearsonr(original.legacy_level, original.legacy_repeat)
        f = r**2 * (len(original) - 2) / (1 - r**2)

    def rates(data, col):
        return data.groupby("legacy_level")[col].mean().tolist()

    def temporal(g):
        y = g.legacy_level > 2
        check(y.nunique() == 2, "One class missing")
        return float(((g.trial > 20) == y).groupby(y).mean().mean())

    def forward(data):
        valid = data.dropna(subset=["stay_next"])
        by_person = valid.groupby(["person", "legacy_level"]).stay_next.mean().unstack()
        delta = (by_person[4] - by_person[1]).dropna()
        check(len(delta) > 1, "Too few complete participants")
        lo, hi = stats.t.interval(0.95, len(delta) - 1, loc=delta.mean(), scale=stats.sem(delta))
        return dict(
            n=len(valid),
            rates=rates(valid, "stay_next"),
            participant_rates=by_person.mean().tolist(),
            paired_n=len(delta),
            paired_high_minus_low=float(delta.mean()),
            ci95=[lo, hi],
        )

    # For each identical t -> t+1 transition, swap only the outcome used as predictor.
    transitions = df.copy()
    transitions["later_level"] = df.groupby(["person", "run"]).legacy_level.shift(-1)
    transitions = transitions.dropna(subset=["stay_next", "later_level"])
    aligned = transitions.groupby(["person", "legacy_level"]).stay_next.mean().unstack()
    late = transitions.groupby(["person", "later_level"]).stay_next.mean().unstack()
    check(len(transitions) == answered.stay_next.count(), "Unmatched transitions")
    both = (aligned[4] - aligned[1]).notna() & (late[4] - late[1]).notna()
    timing = dict(
        n=len(transitions),
        people=int(both.sum()),
        outcome_before_choice=float((aligned[4] - aligned[1])[both].mean()),
        outcome_after_choice=float((late[4] - late[1])[both].mean()),
    )

    return dict(
        participants=int(df.person.nunique()),
        feedback=len(answered),
        legacy=dict(n=len(original), f=f, p=p, rates=rates(original, "legacy_repeat")),
        matched_high_minus_low=timing,
        next_same_runs=forward(original),
        next_both_runs=forward(answered),
        time_only_balanced_accuracy=float(
            np.mean([temporal(g) for _, g in answered.groupby(["person", "run"])])
        ),
    )


def cohort(project, mode):
    folders = sorted((project / "EVfiles").glob("sub-*"))
    if mode == "imaging":
        folders = [f for f in folders if (project / "derivatives/fsl" / f.name).is_dir()]
    else:
        folders = [f for f in folders if (f / "quartile_subj_run1.tsv").is_file()]
    check(len(folders) == (19 if mode == "imaging" else 21), "Recheck cohort membership")
    result = {}
    for task in TASKS:
        df = pd.concat(
            [
                trials(folder, task, archive=True).assign(person=i)
                for i, folder in enumerate(folders)
            ],
            ignore_index=True,
        )
        result[task] = evaluate(df, task)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {mode: cohort(args.project, mode) for mode in ["behavior", "imaging"]}
    report = json.dumps(result, indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        print(report, file=stream)
    print(report)
