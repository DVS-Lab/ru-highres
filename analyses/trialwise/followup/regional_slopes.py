"""Regional time series and trial-map slopes on consistent four-run support."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np
import pandas as pd
from cohorts import groups, frame, stats
from feedback import check
from glm_card import centered, zscore, fit
from manuscript_stats import tsv, holm
from pilot import responses
from prepare import js
from study import put, roots, A, ICT, KEYS, REGS


def indicators(x):
    return pd.get_dummies(x, drop_first=True, dtype=float).to_numpy()


def controls(d, task):
    pos = d.trial.to_numpy() / 40
    extra = [pos, pos**2, d.rt, np.log1p(d.exposure), indicators(d.deck)]
    if task == ICT:
        extra.append(indicators(d.outcome))
    # Orthonormal basis for centered observed covariates; no target-dependent order.
    c = centered(np.column_stack(extra))
    u, s, _ = np.linalg.svd(c, full_matrices=False)
    return u[:, s > s.max() * 1e-10]


def residual(a, b):
    return a - b @ np.linalg.lstsq(b, a, rcond=1e-10)[0]


def slopes(fb, nuisance, c, y, trial, values):
    v = zscore(np.asarray(values, float))
    m = fb.sum(1)
    term = fb @ v
    design = np.column_stack([m, term, nuisance, fb @ c])
    b, rho, cond, _ = fit(design, y)
    # Inflation relative to the same whitened target with only an intercept.
    mat = np.column_stack([design, np.ones(len(y))])
    mat[1:] = mat[1:] - rho * mat[:-1]
    mat[0] *= np.sqrt(1 - rho * rho)
    w = mat[:, 1]
    base = residual(w, mat[:, [-1]])
    r = residual(w, np.delete(mat, 1, axis=1))
    z = v - c @ (c.T @ v)
    check(z @ z > 1e-8 and r @ r > 1e-10, "Unidentified slope")
    return dict(
        ar=b[1],
        film=z @ trial / (z @ z),
        vif=(base @ base) / (r @ r),
        fraction=z @ z / (v @ v),
        rank=c.shape[1],
        condition=cond,
        rho=rho,
    )


def person(job):
    s, paired = job
    _, w, *_ = roots()
    f = w / "cache" / s
    grid = np.load(f / "regions.npz")
    shared = np.ones(len(grid["xyz"]), bool)
    if paired:
        with np.load(Path(os.environ["CARD"]) / "people" / s / "card_1.npz") as a:
            shared = a["shared"]
    meta = {r["key"]: r for r in js(f / "done.json")}
    rows = []
    levels = []
    for task, j in KEYS:
        k = f"{task}_{j}"
        d = frame(f, task, j)
        with np.load(f / (k + "_fit.npz")) as src:
            x, y = src["x"], src["y"]
        maps = np.load(f / (k + "_24.npy"), mmap_mode="r")
        seconds = 2 * np.arange(len(x)) + meta[k]["start"]
        fb = x[:, : len(d)]
        np.testing.assert_allclose(
            fb, centered(responses(seconds, d.onset, d.duration)), atol=1e-6
        )
        a = responses(seconds, d.choice_onset, d.choice_duration)
        nuisance = np.column_stack([x[:, len(d) :], zscore(a @ indicators(d.deck))])
        targets = (
            {"points": d.points}
            if task == A
            else {
                "expectedness": -d.surprise_bits,
                "programmed": d.programmed,
                "update": d.shift_pp,
            }
        )
        labels = pd.get_dummies(d.level, dtype=float)
        check(len(labels.columns) == 4, "Missing level")
        adjusted = controls(d, task)
        for roi in REGS:
            for spec in ["historical", "four", "adjusted"]:
                mask = grid[roi] & shared if spec == "historical" else grid[roi]
                signal = y[:, mask].mean(1).astype(float)
                trial = maps[:, mask].mean(1)
                c = adjusted if spec == "adjusted" else adjusted[:, :0]
                base = dict(subject=s, task=task, run=j, spec=spec, roi=roi)
                for name, v in targets.items():
                    row = slopes(fb, nuisance, c, signal, trial, v)
                    rows.append(dict(**base, target=name, **row))
                mean = fit(np.column_stack([fb.sum(1), nuisance, fb @ c]), signal)[0][0]
                # Level dummies sum to the feedback mean; no redundant intercept.
                coefs = fit(
                    np.column_stack([fb @ labels.to_numpy(), nuisance, fb @ c]), signal
                )[0]
                levels.append(
                    dict(
                        **base,
                        mean=mean,
                        **{f"level{level}": coefs[level - 1] for level in range(1, 5)},
                    )
                )
    return rows, levels


def verify(d, cells):
    a = tsv(Path(os.environ["CARD"]) / "betas.tsv")
    a = a[a.task.isin([A, ICT])]
    keys = ["subject", "roi", "task", "run"]
    ref = a.pivot(index=keys, columns="term", values="value")
    z = cells[cells.spec == "historical"].set_index(keys).loc[ref.index]
    for name in ["mean", "level1", "level2", "level3", "level4"]:
        np.testing.assert_allclose(z[name], ref[name], atol=2e-6)
    b = (
        d[d.spec == "historical"]
        .pivot(index=keys, columns="target", values="ar")
        .loc[ref.index]
    )
    for k, v in [
        ("points", "points_sd"),
        ("expectedness", "S_sd"),
        ("programmed", "P_sd"),
        ("update", "U_sd"),
    ]:
        np.testing.assert_allclose(
            b[k] * (-1 if k == "expectedness" else 1), ref[v], atol=2e-6, equal_nan=True
        )
    print("Verified historical rows", len(ref), flush=True)


def summarize(d, cells):
    effects = []
    direct = []
    diagnostics = []
    level_summary = []
    for sample, ids in groups().items():
        for spec in ["historical", "four", "adjusted"]:
            if sample == "complete" and spec == "historical":
                continue
            z = d[d.subject.isin(ids) & (d.spec == spec)]
            for (roi, target), part in z.groupby(["roi", "target"]):
                diagnostics.append(
                    dict(
                        sample=sample,
                        spec=spec,
                        roi=roi,
                        target=target,
                        runs=len(part),
                        vif_median=part.vif.median(),
                        vif_max=part.vif.max(),
                        min_fraction=part.fraction.min(),
                        max_condition=part.condition.max(),
                        rank_min=part["rank"].min(),
                        rank_max=part["rank"].max(),
                    )
                )
            for (roi, task), part in cells[
                cells.subject.isin(ids) & (cells.spec == spec)
            ].groupby(["roi", "task"]):
                for k in ["mean", "level1", "level2", "level3", "level4"]:
                    level_summary.append(
                        dict(
                            sample=sample,
                            spec=spec,
                            roi=roi,
                            task=task,
                            term=k,
                            **stats(part.groupby("subject")[k].mean().loc[ids]),
                        )
                    )
            for method in ["ar", "film"]:
                means = {}
                meta = dict(sample=sample, spec=spec, method=method)
                for roi in REGS:
                    x = z[z.roi == roi].pivot(
                        index=["subject", "run"], columns="target", values=method
                    )
                    check(
                        len(x) == 2 * len(ids) and x.notna().all().all(),
                        "Incomplete run pair",
                    )
                    v = x.groupby("subject").mean().loc[ids]
                    v["average"] = (v.points + v.expectedness) / 2
                    v["difference"] = v.points - v.expectedness
                    means[roi] = v.average
                    for name, a in v.items():
                        effects.append(
                            dict(
                                **meta,
                                roi=roi,
                                target=name,
                                **stats(a, flip=roi == "ventral"),
                            )
                        )
                    if spec == "adjusted":
                        for j in (1, 2):
                            for name in ("points", "expectedness"):
                                effects.append(
                                    dict(
                                        **meta,
                                        roi=roi,
                                        target=f"{name}_run{j}",
                                        **stats(x.xs(j, level="run")[name]),
                                    )
                                )
                tests = [
                    dict(
                        **meta, other=r, **stats(means["ventral"] - means[r], flip=True)
                    )
                    for r in REGS[1:]
                ]
                for p, adj in zip(
                    tests, holm(np.array([v["p"] for v in tests])), strict=True
                ):
                    p["holm4"] = adj
                direct.extend(tests)
    put("regional", effects)
    put("specificity", direct)
    put("model_checks", diagnostics)
    put("response", level_summary)


def main():
    o, *_ = roots()
    g = groups()
    with ProcessPoolExecutor(12) as pool:
        a, b = zip(
            *pool.map(person, [(s, s in g["paired"]) for s in g["complete"]]),
            strict=True,
        )
    d = pd.DataFrame(sum(a, []))
    cells = pd.DataFrame(sum(b, []))
    verify(d, cells)
    d.to_csv(o / "slopes.tsv", sep="\t", index=False, mode="x")
    cells.to_csv(o / "cells.tsv", sep="\t", index=False, mode="x")
    summarize(d, cells)


if __name__ == "__main__":
    main()
