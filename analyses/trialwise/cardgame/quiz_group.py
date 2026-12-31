"""Participant-level tests for quiz-uncertainty readouts and incremental prediction."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, t

from deck_data import jackknife
from deck_models import predict_gain
from feedback import check
from manuscript_stats import tsv
from quiz_outcomes import FULL, ROIS, SUBSETS


def tests(x):
    """Rows are independent participants. Each column is a paired effect."""
    n = len(x)
    tval, p = ttest_1samp(x, 0, axis=0)
    m = x.mean(0)
    ci = t.ppf(0.975, n - 1) * x.std(0, ddof=1) / np.sqrt(n)
    leave = (x.sum(0) - x) / (n - 1)
    return pd.DataFrame(
        dict(
            n=n,
            mean=m,
            low=m - ci,
            high=m + ci,
            t=tval,
            p=p,
            positive=(x > 0).sum(0),
            omit_min=leave.min(0),
            omit_max=leave.max(0),
        )
    )


def flips(x):
    """Exact two-sided sign test on sums, with a maximum over ROIs per question.

    Normalize each sum by its sign-invariant L2 norm, monotone in |t|.
    Exploit the symmetry between a sign vector and its negative.
    """
    n, m, k = x.shape
    z = x / np.linalg.norm(x, axis=0)
    ref = abs(z.sum(0)) - 1e-12
    hits = np.zeros((m, k), int)
    peaks = np.zeros_like(hits)
    count = 2 ** (n - 1)
    for i in range(0, count, 4096):
        ids = np.arange(i, min(count, i + 4096))
        signs = 1 - 2 * ((ids[:, None] >> np.arange(n)) & 1)
        perm = abs(signs @ z.reshape(n, -1)).reshape(len(ids), m, k)
        hits += (perm >= ref).sum(0)
        peaks += (perm.max(axis=1, keepdims=True) >= ref).sum(0)
    return hits / count, peaks / count


def add_contrasts(a):
    out = a.copy()
    for name in ("S", "U", "P"):
        out["Q_minus_" + name] = a.Q - a[name]
        if name != "P":
            # The predictors point in opposite directions; Q+S tests Q vs -S.
            out["Q_plus_" + name] = a.Q + a[name]
            out["P_minus_" + name] = a.P - a[name]
            out["Qcore_minus_" + name + "core"] = a.Q_core - a[name + "_core"]
    return out


def summarize(data):
    rows = []
    for readout, batch in data.groupby("readout"):
        g = add_contrasts(batch.drop(columns=["readout", "voxels"]))
        by = [
            g[g.roi == r]
            .drop(columns="roi")
            .set_index("subject", verify_integrity=True)
            .sort_index()
            for r in ROIS
        ]
        check(
            all(v.index.equals(by[0].index) and len(v) == 19 for v in by),
            "Incomplete matched sample",
        )
        x = np.stack([v.to_numpy() for v in by], axis=1)
        vs, ds, ah, ph = x.transpose(1, 0, 2)
        contrast = np.stack(
            [vs - ah, vs - ds, ah - ph, (vs + ds - ah - ph) / 2], axis=1
        )
        for scores, regions in [
            (x, ROIS),
            (contrast, ("VS-AH", "VS-DS", "AH-PH", "striatum-hippocampus")),
        ]:
            tab = tests(scores.reshape(len(x), -1))
            tab["readout"] = readout
            tab["roi"] = np.repeat(regions, scores.shape[2])
            tab["term"] = np.tile(by[0].columns, scores.shape[1])
            if readout in ("mean", "within", "transfer"):
                exact, max4 = flips(scores)
                tab["exact"] = exact.ravel()
                if regions == ROIS:
                    tab["max4"] = max4.ravel()
            rows.append(tab)
    return pd.concat(rows, ignore_index=True)


def model_gain(g, terms):
    ids = np.arange(len(g))
    cols = [FULL.index(k) for k in terms]
    curves = []
    for i in range(-1, len(g)):
        delta, total, _ = predict_gain(g[ids != i], cols)
        curves.append(delta.sum() / total.sum())
    return np.array(curves)


def models(path):
    rows = []
    with np.load(path) as f:
        check(
            tuple(f["regions"]) == ROIS and len(set(f["subjects"])) == 19,
            "Readout roster",
        )
        grams = f["grams"]
    for j, roi in enumerate(ROIS):
        for k, readout in enumerate(["ACT_to_ICT", "mean"]):
            g = grams[:, j, k]
            for label, terms in SUBSETS.items():
                joint = model_gain(g, terms)
                for key in ["joint", "Q", "S", "U"]:
                    delta = (
                        joint
                        if key == "joint"
                        else joint - model_gain(g, [t for t in terms if t != key])
                    )
                    rows.append(
                        dict(
                            roi=roi,
                            readout=readout,
                            model=label,
                            term=key,
                            **jackknife(delta),
                        )
                    )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    a = tsv(args.folder / "scores.tsv")
    check(
        len(a) == 19 * 4 * 11 and not a.duplicated(["subject", "roi", "readout"]).any(),
        "Incomplete scores",
    )
    groups = summarize(a)
    pred = models(args.folder / "grams.npz")
    out = args.folder / "aggregate"
    out.mkdir(exist_ok=False, mode=0o700)
    for key, df in [("estimates", groups), ("predict", pred)]:
        check(
            np.isfinite(df[["mean", "low", "high", "p"]]).all().all(),
            "Nonfinite results",
        )
        df.to_csv(out / (key + ".tsv"), sep="\t", index=False)
    print("Verified group analysis", len(groups), len(pred))


if __name__ == "__main__":
    main()
