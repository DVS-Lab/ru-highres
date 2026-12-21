"""Independent timing controls and run-level QC for the candidate alignment."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from synchronize import cleaned, window


def controls(cache, aligned):
    audit = pd.read_csv(aligned / "audit.tsv", sep="\t").set_index("key")
    grid = np.arange(-30, 31) / 10
    rows = []
    for key, row in audit[audit.screen.eq(True)].iterrows():
        with np.load(cache / (key + ".npz")) as src:
            z = dict(src)
        _, x = cleaned(z, row.hz, row.units)
        other = key[:-1] + ("2" if key[-1] == "1" else "1")
        for pair in (key, other):
            if not (aligned / (pair + ".tsv")).exists():
                continue
            trials = pd.read_csv(aligned / (pair + ".tsv"), sep="\t")
            response = trials.response.to_numpy()
            deck = trials.deck.to_numpy()
            pos, frac = window(z["time"], x, response[:, None] + grid, -0.20, 0.25, row.hz)
            for i, lag in enumerate(grid):
                keep = frac[:, i] >= 0.6
                r = np.nan
                if keep.sum() >= 10 and np.std(deck[keep]) > 0 and np.std(pos[keep, i]) > 0:
                    r = float(np.corrcoef(pos[keep, i], deck[keep])[0, 1])
                rows.append(
                    dict(key=key, pair="matched" if pair == key else "swapped", lag=lag, r=r)
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("aligned", type=Path)
    args = parser.parse_args()
    data = controls(args.cache, args.aligned)
    data.to_csv(args.aligned / "gaze.tsv", mode="x", sep="\t", index=False, na_rep="n/a")
