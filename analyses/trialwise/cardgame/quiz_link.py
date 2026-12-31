"""Does the signed hippocampal contrast predict postscan bonus accuracy?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd

from feedback import check
from learning_order import association, cor, resample, standard
from manuscript_stats import tsv
from premium_prediction import evaluate

TERMS = ("Q_net", "Q", "Q_core", "Q_history")


def predictors(gradient, scores, people):
    for term in TERMS:
        runs = (
            gradient[gradient.term == term]
            .pivot(index="subject", columns="run", values="correlation")
            .loc[people, [1, 2]]
        )
        check(np.isfinite(runs).all().all(), "Incomplete run contrast")
        x = runs.mean(axis=1)
        parts = (
            scores[scores.readout == "mean"]
            .pivot(index="subject", columns="roi", values=term)
            .loc[people]
        )
        np.testing.assert_allclose(x, parts.posterior - parts.anterior, atol=1e-8)
        repeat = cor(standard(runs[1].to_numpy()), standard(runs[2].to_numpy()))
        yield term, "PH-AH", x.to_numpy(), repeat
        if term == "Q_net":
            for j in [1, 2]:
                yield term, f"run{j}", runs[j].to_numpy(), repeat
            for k in ["scaled", "difference_signal"]:
                v = gradient[gradient.term == term].groupby("subject")[k].mean()
                yield term, k, v.loc[people].to_numpy(), np.nan
            for k in ["posterior", "anterior"]:
                yield term, k, parts[k].to_numpy(), np.nan


def link(job):
    (term, metric, x, repeat), y, g = job
    perm = resample(g, 99999)
    assoc = association(x, y, g, perm)
    result = evaluate(y, g, x, y[perm])
    np.testing.assert_allclose(result["partial_r"], assoc["partial_r"])
    return dict(term=term, metric=metric, run_r=repeat, **assoc) | result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("estimates", type=Path)
    cli.add_argument("quiz", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    b = tsv(args.quiz).set_index("subject", verify_integrity=True).sort_index()
    y, g = b.quiz.to_numpy(), b.ict_first.to_numpy()
    grad, scores = (tsv(args.estimates / (k + ".tsv")) for k in ["gradient", "scores"])
    check(
        len(b) == 19
        and g.dtype == bool
        and g.sum() == 8
        and set(grad.subject) == set(b.index) == set(scores.subject)
        and b.quiz.between(0, 1).all()
        and round(y.sum() * 12) == 166,
        "Incorrect quiz or roster",
    )
    np.testing.assert_allclose(12 * y, np.rint(12 * y))
    jobs = [(t, y, g) for t in predictors(grad, scores, b.index)]
    with ProcessPoolExecutor(5) as pool:
        table = pd.DataFrame(pool.map(link, jobs))
    table.to_csv(args.out, sep="\t", index=False, mode="x")
    print("Checked quiz and held-person predictions for", len(b), "participants.")


if __name__ == "__main__":
    main()
