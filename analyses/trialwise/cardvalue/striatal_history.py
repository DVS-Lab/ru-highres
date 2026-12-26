"""Separate deck-contingent experience, letter repetition and programmed frequencies."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from cohorts import groups, exact
from feedback import check
from manuscript_stats import tsv, interval, holm
from study import ICT
from value_data import CARD, OUT, PRIOR, W
from value_targets import projector
from loso import jack

ROIS = ("ventral", "dorsal")
FOCAL = ("E_given_PFR", "P_given_EFR", "F_given_EPR")
SPECS = {
    "E": ("E", ""),
    "P": ("P", ""),
    "F": ("F", ""),
    "C": ("C", ""),
    "programmed_raw": ("p", ""),
    "reset": ("L", ""),
    "E_given_P": ("E", "P"),
    "P_given_E": ("P", "E"),
    "E_given_FR": ("E", "FR"),
    "F_given_ER": ("F", "ER"),
    "E_given_PFR": ("E", "PFR"),
    "P_given_EFR": ("P", "EFR"),
    "F_given_EPR": ("F", "EPR"),
    "E_given_rawPFR": ("E", "pFR"),
    "rawP_given_EFR": ("p", "EFR"),
    "E_within_cells": ("E", "BRF"),
    "E_given_P_other": ("E", "POR"),
    "E_given_PR_local": ("E", "PRf"),
    "reset_given_PR_local": ("L", "PRf"),
    "E_given_P_bins_FR": ("E", "TFR"),
    "C_given_PFR": ("C", "PFR"),
    "P_given_FR": ("P", "FR"),
    "rawP_given_FR": ("p", "FR"),
}
DIFFS = (
    ("E", "P"),
    ("E", "F"),
    ("E", "C"),
    ("E", "reset"),
    ("E", "E_given_PFR"),
    ("E_given_PR_local", "reset_given_PR_local"),
    ("E_given_PFR", "P_given_EFR"),
    ("E_given_PFR", "F_given_EPR"),
    ("E_given_FR", "P_given_FR"),
)


def history(d):
    from probability_history import accumulate

    a = accumulate(d)
    np.testing.assert_allclose(d.programmed, a.P)
    np.testing.assert_allclose(-d.surprise_bits, np.log2(a.Q))
    letter = d.groupby("outcome").cumcount()
    local = d.groupby(["run", "outcome"])
    lag = local.trial.diff()
    hits = d.groupby(["run", "deck", "outcome"]).cumcount()
    n = d.groupby(["run", "deck"]).cumcount()
    new = d.assign(
        E=np.log2(a.Q),
        P=np.log2(a.P),
        p=a.P,
        C=np.log2(1 + a.C),
        F=np.log2(1 + letter),
        O=np.log2(1 + letter - a.C),
        f=np.log2(1 + local.cumcount()),
        L=np.log2((1 + hits) / (4 + n)),
        first=lag.isna().astype(float),
        gap=np.log2(lag.fillna(1)),
        local_hits=hits,
        local_n=n,
    )
    np.testing.assert_allclose(new.E, new.C - np.log2(4 + d.exposure))
    np.testing.assert_allclose(new.E[d.run == 1], new.L[d.run == 1])
    return new


def terms(d, keys):
    extra = {
        "R": d[["first", "gap"]].to_numpy(),
        "B": pd.get_dummies(d.deck.astype(str) + ":" + d.outcome).to_numpy(float),
        "T": pd.get_dummies(d.p).to_numpy(float),
    }
    return np.column_stack(
        [extra[k] if k in extra else d[k].to_numpy(float) for k in keys]
    )


def project(base, d, keys):
    if not keys:
        return base
    a = base @ terms(d, keys)
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    z = u[:, s > 1e-9]
    return base - z @ z.T


def unit(x):
    n = np.linalg.norm(x, axis=0)
    check(np.all(n > 1e-9), "No residual variation")
    return x / n


def scores(q, x, y):
    a = unit(q @ x).T @ unit(q @ y)
    return np.stack([a[..., 0], a[..., 1], a[..., 0] - a[..., 1]], -1)


def geometry(d, q):
    e, p, c, f = (unit(q @ d[k].to_numpy()) for k in "EPCF")
    row = {
        "E_C": e @ c,
        "E_P": e @ p,
        "E_F": e @ f,
        "P_F": p @ f,
        "E_left_after_C": 1 - (e @ c) ** 2,
    }
    for name in FOCAL + ("E_within_cells",):
        k, others = SPECS[name]
        a = d[k].to_numpy()
        z = project(q, d, others) @ a
        row[name] = z @ z / np.sum((q @ a) ** 2)
    return row


def held(train, test):
    # Held-run nuisance and scale are descriptive conditioning, not prospective forecasts.
    x, y = train
    z, t = test
    check(np.linalg.matrix_rank(x) == x.shape[1], "Unidentified training model")
    coef = np.linalg.lstsq(x, y, rcond=1e-10)[0]
    return 1 - np.sum((t - z @ coef) ** 2, axis=0) / np.sum(t * t, axis=0)


def conditioned(rows, name):
    inputs = []
    for d, y in rows:
        q = project(projector(d, "E"), d, "R")
        z = unit(q @ y)
        inputs.append(
            (unit(q @ terms(d, name)), np.column_stack([z, z[:, 0] - z[:, 1]]))
        )
    return inputs


def cross_run(rows):
    columns = ("E", "P", "F", "C", "L", "EP", "EF", "PF", "EPF")
    result = {}
    for name in columns:
        inputs = conditioned(rows, name)
        result[name] = np.stack(
            [held(inputs[1], inputs[0]), held(inputs[0], inputs[1])]
        )
    for left, right in [
        ("E", "P"),
        ("E", "F"),
        ("E", "C"),
        ("E", "L"),
        ("EPF", "PF"),
        ("EPF", "EF"),
        ("EPF", "EP"),
    ]:
        result[left + "_minus_" + right] = result[left] - result[right]
    return result


def new_person(inputs):
    # A person's two runs are always held or dropped together.
    n = len(inputs)
    grams = np.stack([sum(x.T @ x for x, y in runs) for runs in inputs])
    rhs = np.stack([sum(x.T @ y for x, y in runs) for runs in inputs])
    values = np.empty((n, n + 1, 3))
    for i, runs in enumerate(inputs):
        for k in range(n + 1):
            train = (np.arange(n) != i) & (np.arange(n) != k - 1)
            coef = np.linalg.solve(grams[train].sum(0), rhs[train].sum(0))
            values[i, k] = np.mean(
                [1 - ((y - x @ coef) ** 2).sum(0) / (y * y).sum(0) for x, y in runs], 0
            )
    return values


def shared(values):
    table = {k: new_person([r[k] for r in values]) for k in values[0]}
    for left, right in [
        ("E", "P"),
        ("E", "F"),
        ("E", "C"),
        ("E", "L"),
        ("EPF", "PF"),
        ("EPF", "EF"),
        ("EPF", "EP"),
    ]:
        table[left + "_minus_" + right] = table[left] - table[right]
    export(
        "shared",
        [
            dict(model=k, roi=roi, **jack(z[:, :, i]))
            for k, z in table.items()
            for i, roi in enumerate(("VS", "DS", "gap"))
        ],
    )


def run_correlations(rows):
    traces = []
    design = []
    for d, y in rows:
        q = projector(d, "E")
        design.append(geometry(d, q))
        one = {}
        for name, (k, others) in SPECS.items():
            p = project(q, d, others)
            check(np.trace(p) > 5, "Low residual df")
            one[name] = scores(p, d[k].to_numpy(), y)
        for left, right in DIFFS:
            one[left + "_minus_" + right] = one[left] - one[right]
        traces.append(one)
    return {k: np.stack([r[k] for r in traces]) for k in traces[0]}, design


def replay(rows, index):
    from learning_history import starting, letters

    first = rows[0][0]
    d, y = rows[1]
    rng = np.random.default_rng([261234, index])
    initial = starting(first, rng, 2000)
    deck, letter = letters(d)
    counts = initial[:, deck, letter] + d.local_hits.to_numpy()
    totals = initial.sum(-1)[:, deck] + d.local_n.to_numpy()
    np.testing.assert_allclose(
        totals, np.broadcast_to(4 + d.exposure.to_numpy(), totals.shape)
    )
    e = np.log2(counts / totals).T
    np.testing.assert_allclose(e[:, 0], d.E)
    result = {}
    for name, keys in [("original", ""), ("conditional", "PRf")]:
        q = project(projector(d, "E"), d, keys)
        result[name] = scores(q, e, y)
    return result


def native(s, runs, sensitivity=False):
    from regional_slopes import (
        controls,
        indicators,
        slopes,
        responses,
        zscore,
        centered,
    )
    from prepare import js

    folder = W / "cache" / s
    masks = np.load(folder / "regions.npz")
    meta = {a["key"]: a for a in js(folder / "done.json")}
    prior = tsv(PRIOR / "slopes.tsv")
    prior = prior[
        (prior.subject == s) & (prior.spec == "adjusted") & (prior.task == ICT)
    ].set_index(["run", "target", "roi"])
    kinds = ("ar", "film")
    traces = {k: [] for k in kinds}
    for i, d in enumerate(runs, 1):
        stem = f"{ICT}_{i}"
        with np.load(folder / (stem + "_fit.npz")) as fit:
            x, y = fit["x"], fit["y"]
        maps = np.load(folder / (stem + "_24.npy"), mmap_mode="r")
        t = np.arange(len(x)) * 2 + meta[stem]["start"]
        fb = x[:, : len(d)]
        np.testing.assert_allclose(
            fb, centered(responses(t, d.onset, d.duration)), atol=1e-6
        )
        decision = responses(t, d.choice_onset, d.choice_duration)
        nuisance = np.column_stack(
            [x[:, len(d) :], zscore(decision @ indicators(d.deck))]
        )
        base = controls(d, ICT)
        signals = [
            (y[:, masks[r]].mean(1).astype(float), maps[:, masks[r]].mean(1))
            for r in ROIS
        ]
        one = {k: {} for k in kinds}
        targets = (
            ("P_given_FR", "rawP_given_FR", "E_given_FR", "rawP_given_EFR")
            if sensitivity
            else (
                "E",
                "P",
                "F",
                "programmed_raw",
                "E_given_P",
                "E_given_FR",
                *FOCAL,
                "E_within_cells",
                "C_given_PFR",
            )
        )
        for name in targets:
            k, other = SPECS[name]
            c = base
            if other:
                u, sigma, _ = np.linalg.svd(
                    np.column_stack([base, centered(terms(d, other))]),
                    full_matrices=False,
                )
                c = u[:, sigma > 1e-9]
            fits = [slopes(fb, nuisance, c, a, b, d[k]) for a, b in signals]
            for method in kinds:
                v = [a[method] for a in fits]
                if name in ("E", "programmed_raw"):
                    old = "expectedness" if name == "E" else "programmed"
                    np.testing.assert_allclose(
                        v, [prior.loc[(i, old, r), method] for r in ROIS], atol=1e-7
                    )
                one[method][name] = np.array([*v, v[0] - v[1]])
        for method in kinds:
            if sensitivity:
                for other in ("P_given_FR", "rawP_given_FR"):
                    one[method]["E_given_FR_minus_" + other] = (
                        one[method]["E_given_FR"] - one[method][other]
                    )
            traces[method].append(one[method])
    return {
        m: {k: np.stack([r[k] for r in a]) for k in a[0]} for m, a in traces.items()
    }


def person(job):
    mode, index, s = job
    trial = tsv(CARD / "trials.tsv")
    d = history(
        trial[(trial.subject == s) & (trial.task == ICT)].reset_index(drop=True)
    )
    runs = [r.reset_index(drop=True) for _, r in d.groupby("run")]
    check(len(runs) == 2 and all(np.isfinite(r.E).all() for r in runs), "ICT support")
    if mode in ("native", "sensitivity"):
        return native(s, runs, mode == "sensitivity")
    folder = OUT / "aligned"
    with np.load(folder / "atlas.npz") as atlas, np.load(folder / (s + ".npz")) as a:
        valid = np.logical_and.reduce(
            [
                a[k]
                for k in a.files
                if k.startswith(("affective", "informative")) and k.endswith("_ok")
            ]
        )
        rows = []
        for i, r in enumerate(runs, 1):
            maps = a[f"{ICT}_{i}"]
            y = np.column_stack(
                [maps[:, valid & atlas[roi]].astype(float).mean(1) for roi in ROIS]
            )
            check(len(r) == len(y) and np.isfinite(y).all(), "Alignment")
            rows.append((r, y))
    if mode == "replay":
        return replay(rows, index)
    if mode == "prediction":
        return cross_run(rows)
    if mode == "shared":
        return {
            k: conditioned(rows, k)
            for k in ("E", "P", "p", "F", "L", "C", "EP", "EF", "PF", "EPF")
        }
    return run_correlations(rows)


def summary(v):
    return dict(
        **interval(v),
        exact=exact(v),
        delete_min=((sum(v) - v) / 18).min(),
        delete_max=((sum(v) - v) / 18).max(),
    )


def export(name, rows):
    f = Path(os.environ["HIST"]) / "export" / (name + ".tsv")
    frame = pd.DataFrame(rows)
    check(
        not frame.empty and not {"subject", "person", "path"} & set(frame),
        "Invalid export",
    )
    frame.to_csv(f, index=False, sep="\t", mode="x")


def report(name, values):
    rows = []
    for key in values[0]:
        mat = np.stack([v[key] for v in values])
        check(
            mat.shape == (19, 2, 3) and np.isfinite(mat).all(), "Missing observations"
        )
        for run, x in [
            ("both", mat.mean(1)),
            ("first", mat[:, 0]),
            ("second", mat[:, 1]),
            ("change", mat[:, 1] - mat[:, 0]),
        ]:
            for roi, v in zip(("VS", "DS", "gap"), x.T, strict=True):
                rows.append(dict(model=key, roi=roi, run=run, **summary(v)))
    data = pd.DataFrame(rows)
    if name == "correlations":
        select = (data.run == "both") & (data.roi == "gap") & data.model.isin(FOCAL)
        data.loc[select, "holm3"] = holm(data.loc[select, "p"].to_numpy())
    if name in ("correlations", "ar", "film"):
        ref = tsv(Path(os.environ["REVIEW"]) / "export/contrasts.tsv")
        reference = "direct" if name == "correlations" else name
        for roi, label in [("VS", "VS_ICT"), ("DS", "DS_ICT"), ("gap", "ICT_gap")]:
            target = ref[
                (ref.model == reference) & (ref.run == "both") & (ref.contrast == label)
            ]
            new = data[(data.model == "E") & (data.run == "both") & (data.roi == roi)]
            np.testing.assert_allclose(
                new[["mean", "low", "high", "p"]],
                target[["mean", "low", "high", "approx_p"]],
                atol=1e-8,
            )
    export(name, data)


def main(mode):
    ids = groups()["main"]
    check(len(ids) == len(set(ids)) == 19, "Roster")
    jobs = [(mode, i, s) for i, s in enumerate(ids)]
    with ProcessPoolExecutor(5) as pool:
        values = list(pool.map(person, jobs))
    if mode == "shared":
        shared(values)
    elif mode in ("native", "sensitivity"):
        for m in ("ar", "film"):
            report(
                m if mode == "native" else m + "_sensitivity", [d[m] for d in values]
            )
    elif mode == "replay":
        rows = []
        for key in values[0]:
            for i, roi in enumerate(("VS", "DS", "gap")):
                z = np.stack([r[key][:, i] for r in values])
                check(z.shape == (19, 2001), "Replay count")
                actual = z[:, 0]
                sims = z[:, 1:]
                null = sims.mean(0)
                v = actual - sims.mean(1)
                tails = (1 + sum(abs(null - null.mean()) >= abs(v.mean()))) / (
                    len(null) + 1
                )
                rows.append(
                    dict(
                        model=key,
                        roi=roi,
                        observed=actual.mean(),
                        simulated=null.mean(),
                        q025=np.quantile(null, 0.025),
                        q975=np.quantile(null, 0.975),
                        tail=tails,
                        **summary(v),
                    )
                )
        export(mode, rows)
    elif mode == "correlations":
        results, geometry = zip(*values, strict=True)
        report(mode, results)
        rows = []
        for k in geometry[0][0]:
            v = np.array([[z[k] for z in person] for person in geometry])
            for run, x in [
                ("both", v.mean(1)),
                ("first", v[:, 0]),
                ("second", v[:, 1]),
            ]:
                rows.append(
                    dict(
                        metric=k,
                        run=run,
                        n=len(x),
                        mean=x.mean(),
                        median=np.median(x),
                        minimum=x.min(),
                        maximum=x.max(),
                    )
                )
        export("geometry", rows)
    else:
        report(mode, values)
    print("Verified", mode, len(ids), "participants")


if __name__ == "__main__":
    check(
        sys.argv[1]
        in ("correlations", "native", "prediction", "replay", "shared", "sensitivity"),
        "Mode",
    )
    main(sys.argv[1])
