"""Run frozen FILM redetermination of quiz uncertainty and transfer, offline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feedback import check
from manuscript_stats import tsv
from prepare import js, digest
from quiz_outcomes import KEYS, ROIS, person


def verify(rows, path):
    ref = tsv(path)
    keys = ["subject", "roi", "source", "i", "j", "history1", "history2"]
    check(len(ref) == len(rows) == 19 * 4 * 8, "Incomplete directed folds")
    m = rows.merge(ref, on=keys, validate="one_to_one", suffixes=("", "_old"))
    check(len(m) == len(ref), "History or fold mismatch")
    np.testing.assert_allclose(
        m[["P", "S", "U"]], m[["P_old", "S_old", "U_old"]], atol=1e-8, rtol=0
    )


def evaluate(folder):
    files = [folder / "regions.npz"]
    for t, j in KEYS:
        files.extend(folder / f"{t}_{j}{suffix}" for suffix in (".tsv", "_24.npy"))
    data = person(folder)
    return data, {str(f): digest(f) for f in files}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    os.umask(0o077)
    people = js(args.cache / "groups.json")["screen19"]
    check(len(set(people)) == len(people) == 19, "Roster")
    args.output.mkdir(mode=0o700, exist_ok=False)
    print("Starting", len(people), "participants;", args.workers, "workers", flush=True)
    inputs = {str(p): digest(p) for p in [args.cache / "groups.json", args.reference]}
    results = []
    with ProcessPoolExecutor(args.workers) as pool:
        for data, hashes in pool.map(
            evaluate, [args.cache / "cache" / s for s in people]
        ):
            results.append(data)
            inputs.update(hashes)
            print("Completed", len(results), "of", len(people), flush=True)
    scores, raw, diagnostics, trials, grams = zip(*results, strict=True)
    frames = {
        key: pd.DataFrame([r for batch in rows for r in batch])
        for key, rows in [
            ("scores", scores),
            ("folds", raw),
            ("diagnostics", diagnostics),
        ]
    }
    frames["trials"] = pd.concat(trials, ignore_index=True)
    verify(frames["folds"], args.reference)
    check(len(frames["trials"]) == 1461, "ICT decisions")
    for k, df in frames.items():
        check(np.isfinite(df.select_dtypes("number")).all().all(), "Invalid results")
        df.to_csv(args.output / (k + ".tsv"), sep="\t", index=False)
    np.savez(
        args.output / "grams.npz", subjects=people, regions=ROIS, grams=np.stack(grams)
    )
    (args.output / "inputs.sha256").write_text(
        "".join(f"{v}  {k}\n" for k, v in inputs.items())
    )
    print("Verified 608 directed folds and 1461 ICT outcomes.", flush=True)


if __name__ == "__main__":
    main()
