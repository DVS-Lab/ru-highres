"""Does held-out point-pattern expression relate to repeating the deck next?"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from cross_task import ACT, ICT
from feat_queue import save_table
from feedback import check
from feedback_sensitivity import film_inputs, summaries
from searchlight import label_set, local_patterns, predict
from transfer_qc import screening


def standardize(x):
    sd = np.std(x, ddof=1)
    check(np.isfinite(sd) and sd > 1e-10, "Constant decoder output")
    return (x - np.mean(x)) / sd


def expression(blocks, points, task, run):
    """Each run's pattern is scored only by decoders trained on other scans."""
    target = blocks[task, run]
    sources = [3 - run] if task == ACT else [1, 2]
    scores = []
    for k in sources:
        train = blocks[ACT, k]
        pred = predict(train, target, points[k], np.array([train.shape[2]]))[0, :, 0]
        scores.append(standardize(pred))
    return standardize(np.mean(scores, axis=0))


def association(events, score, task):
    """One conditional linear-probability slope per participant, task and region."""
    rows = events.assign(expression=score)
    following = rows.groupby("run").trial.shift(-1) == rows.trial + 1
    check((rows.stay_next.notna() == following).all(), "Transition crosses a miss or run")
    same = rows.groupby("run").deck.shift(-1) == rows.deck
    np.testing.assert_array_equal(rows.loc[following, "stay_next"], same[following])
    d = rows[following]
    check(d.run.nunique() == 2, "Missing transitions")
    time = d.trial.to_numpy() / 40
    cells = pd.get_dummies(d.deck.astype(str) + ":" + d.outcome.astype(str))
    parts = [
        np.ones(len(d)),
        d.run,
        time,
        time**2,
        d.rt,
        d.exposure,
        np.log1p(d.exposure),
        d.legacy_repeat,
        d.fd,
        cells,
    ]
    if task == ICT:
        parts.extend([d.p_prior, d.shift_pp])
    conf = np.column_stack(parts).astype(float)
    x = np.column_stack([conf, d.expression])
    beta, _, rank, _ = np.linalg.lstsq(x, 100 * d.stay_next.to_numpy(), rcond=1e-10)
    check(
        rank == np.linalg.matrix_rank(conf) + 1 and len(x) > rank and np.isfinite(beta).all(),
        "Unidentified choice slope",
    )
    return dict(
        slope=beta[-1], pairs=len(d), df=len(d) - rank, constant_choice=d.stay_next.nunique() == 1
    )


def person(arrays, masks, events):
    check(sorted(rows.scan.iloc[0] for rows in events.values()) == [1, 2, 3, 4], "Repeated scan")
    points = {i: label_set(events[ACT, i], ACT, ("points",))[0] for i in (1, 2)}
    records = []
    for roi, mask in masks.items():
        ids = np.flatnonzero(mask)[None]
        blocks = {key: local_patterns(x.T, ids) for key, x in arrays.items()}
        row = dict(roi=roi)
        for task in (ACT, ICT):
            tables = [events[task, i] for i in (1, 2)]
            scores = [expression(blocks, points, task, i) for i in (1, 2)]
            result = association(pd.concat(tables, ignore_index=True), np.concatenate(scores), task)
            row[task] = result.pop("slope")
            row.update({f"{task}_{k}": v for k, v in result.items()})
        row["difference"] = row[ACT] - row[ICT]
        records.append(row)
    return records


def run(batch, out):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(subjects) == len(set(subjects)) == 19, "Incomplete release")
    rows = []
    for sub in subjects:
        arrays, masks, events, _ = film_inputs(batch, sub)
        rows.extend(dict(subject=sub, **row) for row in person(arrays, masks, events))
    scores = pd.DataFrame(rows)
    summary = summaries(
        scores.assign(model="choice", train=ACT),
        {"choice": [ACT, ICT, "difference"]},
        screening(batch, subjects),
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    save_table(out / "choice.tsv", scores)
    save_table(out / "choice_summary.tsv", summary)
    for task in (ACT, ICT):
        print(
            task,
            "pairs/constant participants/min df",
            scores.drop_duplicates("subject")[task + "_pairs"].sum(),
            scores.drop_duplicates("subject")[task + "_constant_choice"].sum(),
            scores[task + "_df"].min(),
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
