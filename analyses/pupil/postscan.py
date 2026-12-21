"""Match saved postscan choices to letter histories without pooling archive copies."""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from evidence import LETTERS, bonus_accuracy, score_letters
from paired import check


def postscan_summary(accuracy, ease, condition, exchange, price):
    for values, allowed, n in [
        (accuracy, [0, 1], 12),
        (ease, [0, 1], 12),
        (condition, [1, 2], 108),
        (exchange, [0, 1], 108),
        (price, [1, 3, 5, 7], 108),
    ]:
        check(values.shape == (n,) and np.isin(values, allowed).all(), "Unexpected task coding")
    check(ease.sum() == 8 and sum(condition == 1) == 54, "Unexpected task balance")
    check(
        not np.any(((price == 1) & (exchange == 1)) | ((price == 7) & (exchange == 0))),
        "Invalid premium flag",
    )
    return dict(
        correct=int(accuracy.sum()),
        easy_correct=int(accuracy[ease == 1].sum()),
        hard_correct=int(accuracy[ease == 0].sum()),
        points_premium=int(exchange[condition == 1].sum()),
        information_premium=int(exchange[condition == 2].sum()),
    )


def letter_history(folder):
    files = sorted(
        f
        for f in folder.iterdir()
        if re.fullmatch(folder.name + r"_inf(?:ormative)?feedback_[1-4]\.mat", f.name)
    )
    check(len(files) == 2, "Expected two letter runs")
    rows = []
    for f in files:
        data = loadmat(f, simplify_cells=True)["data"]
        check(len(data) == 40, "Unexpected run length")
        for v in data:
            if v["lapse"]:
                continue
            check(
                v["choice"] in tuple(LETTERS) and v["deckchoice"] in (1, 2, 3), "Invalid feedback"
            )
            rows.append(dict(deck=v["deckchoice"], outcome=v["choice"]))
    return pd.DataFrame(rows)


def read(folder):
    bonus = loadmat(folder / (folder.name + "_BonusGame.mat"), simplify_cells=True)
    orders = loadmat(folder / (folder.name + "_wtp.mat"), simplify_cells=True)["data"]
    actual = postscan_summary(
        bonus["accuracy"],
        bonus["trialease"],
        *(np.array([v[k] for v in orders]) for k in ("condition", "exchange", "price")),
    )
    rows = letter_history(folder)
    return dict(
        actual,
        letters=len(rows),
        shift_pp=float(score_letters(rows).mean()),
        model_accuracy=bonus_accuracy(rows),
    )


def inventory(behavior, project, aligned):
    audit = pd.read_csv(aligned / "audit.tsv", sep="\t")
    screened = {k.split("_")[0] for k in audit.loc[audit.screen.eq(True), "key"] if "_inf_" in k}
    results = []
    for folder in sorted(behavior.iterdir()):
        if not (folder.is_dir() and folder.name.isdecimal()):
            continue
        subject = "sub-" + folder.name
        bonus = (folder / (folder.name + "_BonusGame.mat")).is_file()
        purchase = (folder / (folder.name + "_wtp.mat")).is_file()
        row = dict(
            person=subject,
            behavior=(project / "EVfiles" / subject / "quartile_subj_run1.tsv").is_file(),
            imaging=(project / "derivatives/fsl" / subject).is_dir(),
            eye=subject in screened,
            bonus=bonus,
            purchase=purchase,
        )
        if bonus and purchase:
            row.update(read(folder))
        results.append(row)
    return results


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("behavior", "project", "aligned", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = inventory(args.behavior, args.project, args.aligned)
    with args.output.open("x") as stream:
        print(json.dumps(rows, indent=2, allow_nan=False), file=stream)
