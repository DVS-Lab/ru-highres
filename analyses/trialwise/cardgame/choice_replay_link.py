"""Recover per-person held-out log scores for the existing letter-schedule null."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from deck_learning import held_out
from deck_replay import person
from feedback import check


def init(data):
    global DATA
    DATA = data


def score(i):
    samples = [
        (np.concatenate([v["base"], v["extra"][i]], axis=2), v["y"]) for v in DATA
    ]
    width = samples[0][0].shape[-1]
    return [
        (full - base).mean()
        for _, ((base, _), (full, _)) in held_out(samples, -1, (width - 1, width))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--choice", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    subjects = json.loads((args.cache / "groups.json").read_text())["screen19"]
    check(len(set(subjects)) == len(subjects) == 19, "Missing participant")
    fit = pd.read_csv(args.choice, sep="\t", index_col=0)
    check(set(subjects) == set(fit.index) and fit.index.is_unique, "Choice roster")
    draws = 500
    with ProcessPoolExecutor(6) as pool:
        data = list(
            pool.map(
                person,
                [(args.cache / "cache" / s, i, draws) for i, s in enumerate(subjects)],
            )
        )
    init(data)
    obs = score(0)
    np.testing.assert_allclose(obs, fit.loc[subjects, "evsi_gain"], atol=1e-7)
    print("Verified held-person choice scores", len(obs), flush=True)
    with ProcessPoolExecutor(6, initializer=init, initargs=(data,)) as pool:
        null = list(pool.map(score, range(1, draws + 1), chunksize=2))
    pd.DataFrame([obs, *null], columns=subjects).to_csv(
        args.output, sep="\t", index=False, mode="x"
    )
    print("Completed matched schedules", len(null))


if __name__ == "__main__":
    main()
