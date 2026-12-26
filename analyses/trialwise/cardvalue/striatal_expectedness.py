"""Paired striatal comparisons for ACT points and ICT expectedness, not surprise."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from cohorts import groups, exact
from feedback import check
from loso import people, source, refits, jack
from manuscript_stats import tsv
from striatum import ROIS, cube, contrasts, factorial
from study import A, ICT
from value_data import OUT, PRIOR
from value_targets import convert

MODELS = ("direct", "GL", "GN")


def directions(weights):
    """A one-feature decoder can only change the sign of a correlation."""
    w = np.asarray(weights, float)
    n = len(w)
    d = np.stack([refits(w, i, np.ones(n, bool)) for i in range(n)])
    if not np.isfinite(d).all() or np.any(np.abs(d) < 1e-12):
        raise ValueError("Undefined scalar orientation")
    return np.sign(d)


def region(roi, ids):
    data = []
    weights = {k: [] for k in MODELS[1:]}
    roster = []
    for s, main, runs in people(roi, True):
        roster.append(s)
        values = []
        for task, k in [(A, "points"), (ICT, "E"), (ICT, "U")]:
            row = []
            for i in (1, 2):
                d, x = main[task, i]
                if k == "E":
                    np.testing.assert_allclose(np.log2(d.p_prior), -d.surprise_bits)
                row.append(float(convert(d, k, x[:, 0])))
            values.append(row)
        data.append(values)
        for k in weights:
            weights[k].append(np.mean([source(d, v[0], k).item() for d, v in runs]))
    check(roster == ids and np.isfinite(data).all(), "Incomplete sample")
    signs = {k: directions(weights[k]) for k in weights}
    signs["direct"] = np.ones_like(signs["GL"])
    return np.asarray(data), signs


def interaction_cells(z):
    # person x region x target x refit. Preserve pairing through every deletion.
    if (
        z.ndim != 4
        or z.shape[1:3] != (2, 3)
        or z.shape[3] != len(z) + 1
        or not np.isfinite(z).all()
    ):
        raise ValueError("Incomplete region by target data")
    result = contrasts(z[:, :, :2])
    old = contrasts(z[:, :, [0, 2]])
    for name in ("VS_task", "DS_task", "interaction"):
        result[name + "_using_update"] = old[name]
        result[name + "_change"] = result[name] - old[name]
    np.testing.assert_allclose(
        result["interaction_change"],
        (z[:, 0, 2] - z[:, 0, 1]) - (z[:, 1, 2] - z[:, 1, 1]),
        atol=1e-12,
    )
    return result


def record(x, fixed):
    r = jack(x)
    if fixed:
        np.testing.assert_allclose(x, x[:, [0]] * np.ones_like(x))
        r["exact"] = exact(x[:, 0])
    return r


def check_archive(z, model, roi, ids, archive):
    d = archive[(archive.roi == roi) & (archive.model == model)]
    for i, (key, sign) in enumerate([("points", 1), ("S", -1), ("U", 1)]):
        frozen = (
            d[d.term == key]
            .set_index("subject", verify_integrity=True)
            .loc[ids, "score"]
        )
        np.testing.assert_allclose(z[:, i, 0], sign * frozen, atol=1e-10)


def slopes(ids, folder):
    d = tsv(PRIOR / "slopes.tsv")
    d = d[
        d.spec.eq("adjusted")
        & d.target.eq(d.task.map({A: "points", ICT: "expectedness"}))
    ]
    old = tsv(folder / "export/striatum.tsv")
    old = old[(old["sample"] == "main") & (old.run == "both")]
    for method in ["ar", "film"]:
        x = cube(d, ids, method).mean(-1)
        for key, v in contrasts(x).items():
            a = np.tile(v[:, None], (1, len(ids) + 1))
            r = record(a, True)
            ref = old[(old.method == method) & (old.contrast == key)].iloc[0]
            np.testing.assert_allclose(
                [r[col] for col in ["mean", "low", "high", "approx_p", "exact"]],
                ref[["mean", "low", "high", "p", "exact"]].to_numpy(float),
                atol=1e-10,
            )
            if key == "interaction":
                r.update(factorial(x))
                np.testing.assert_allclose(r["F_p"], r["approx_p"])
            yield dict(model=method, run="both", contrast=key, **r)


def main():
    dest = Path(os.environ["REVIEW"]) / "export"
    ids = groups()["main"]
    check(len(ids) == len(set(ids)) == 19, "Roster")
    archive = tsv(OUT / "loso_people.tsv")
    archive = archive[(archive.bank == "GLS") & (archive.feature == "mean")]
    old = tsv(OUT / "export/new_person.tsv")
    old = old[(old.bank == "GLS") & (old.feature == "mean") & (old.term == "points-U")]
    values = [region(roi, ids) for roi in ROIS]
    rows = list(slopes(ids, Path(os.environ["STR"])))
    checks = []
    for model in MODELS:
        for use, tag in [
            (slice(None), "both"),
            (slice(0, 1), "first"),
            (slice(1, 2), "second"),
        ]:
            parts = []
            for roi, (x, signs) in zip(ROIS, values, strict=True):
                s = signs[model]
                z = x[:, :, use].mean(2)[:, :, None] * s[:, None, :]
                parts.append(z)
                if tag == "both":
                    if model != "direct":
                        check_archive(z, model, roi, ids, archive)
                    checks.append(
                        dict(
                            model=model,
                            roi=roi,
                            n=len(ids),
                            positive=int((s[:, 0] > 0).sum()),
                            unstable=int(np.any(s[:, 1:] != s[:, [0]], axis=1).sum()),
                        )
                    )
            z = np.stack(parts, axis=1)
            cells = interaction_cells(z)
            for name, v in cells.items():
                r = record(v, model == "direct")
                if model == "direct" and name == "interaction":
                    r.update(factorial(z[:, :, :2, 0]))
                    np.testing.assert_allclose(r["F_p"], r["approx_p"])
                rows.append(dict(model=model, run=tag, contrast=name, **r))
            if tag == "both" and model != "direct":
                for key, roi in [
                    ("VS_task", "ventral"),
                    ("DS_task", "dorsal"),
                    ("interaction", "ventral-dorsal"),
                ]:
                    r = jack(cells[key + "_using_update"])
                    ref = old[(old.model == model) & (old.roi == roi)].iloc[0]
                    np.testing.assert_allclose(
                        [r[k] for k in r], ref[list(r)].to_numpy(float), atol=1e-10
                    )
    for filename, data in [("contrasts", rows), ("orientation", checks)]:
        pd.DataFrame(data).to_csv(
            dest / (filename + ".tsv"), sep="\t", index=False, mode="x"
        )
    print(
        "Verified prior regional estimates, held scores and updating comparisons; complete:",
        len(ids),
        len(rows),
    )


if __name__ == "__main__":
    main()
