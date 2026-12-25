"""Paired audit: preserve archived labels and independently check current cell weights."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.stats import f

from archive_rsa import participant
from consistency import inner_g, weight, levels
from feedback import check
from geometry import evaluate
from manuscript_stats import tsv, interval, holm
from prepare import js
from regional import contrasts
from review_rsa import matrices
from simulate_rsa import score
from transfer import KEYS, REGS, ROIS, centered


def stats(x, scans):
    a, b = x[:2], x[2:]
    d = contrasts(a, b)
    m = matrices(a, b)
    d["pooled_average"] = (d["pooled_affective"] + d["pooled_informative"]) / 2
    cross = np.array(
        [[np.corrcoef(np.vstack([left, r]))[:4, 4:].mean() for r in b] for left in a]
    )
    gaps = abs(scans[:2, None] - scans[None, 2:])
    within = d["independent_average"] + d["independent_across"]
    d["all_D"] = within - cross.mean()
    for lag in (1, 3):
        d[f"lag{lag}_D"] = within - cross[gaps == lag].mean()
    z = centered(x.reshape(16, -1))
    gram = z @ z.T / z.shape[1]
    d["G_inner"] = inner_g(gram)
    d["cv_game"] = evaluate(gram)[4]
    return d, m


def worker(job):
    idx, s, folder, screen = job
    grid = np.load(folder / "regions.npz")
    scans = np.array([tsv(folder / f"{t}_{i}.tsv").scan.iloc[0] for t, i in KEYS])
    check(
        sorted(scans) == [1, 2, 3, 4]
        and scans[1] - scans[0] == 2
        and scans[3] - scans[2] == 2,
        "Alternation",
    )
    schedule = levels(folder)
    ranks = [tsv(folder / f"{t}_{i}.tsv").legacy_level.to_numpy() for t, i in KEYS]
    rows = []
    cells = []
    rng = np.random.default_rng([261227, 11, idx])
    for terms in (6, 24):
        trials = [np.load(folder / f"{t}_{i}_{terms}.npy") for t, i in KEYS]
        for name, labels in [("programmed", schedule), ("count_rank", ranks)]:
            maps = np.stack(
                [w @ x for w, x in zip(weight(labels, rng), trials, strict=True)]
            )
            for r in REGS:
                d, mat = stats(maps[:, :, grid[r]], scans)
                rows.append(dict(subject=s, model=name, terms=terms, roi=r, **d))
                if screen and terms == 24:
                    for method, values in mat.items():
                        cells.extend(
                            dict(
                                subject=s,
                                model=name,
                                roi=r,
                                mode=method,
                                row=i,
                                col=j,
                                r=y,
                            )
                            for (i, j), y in np.ndenumerate(values)
                        )
    if screen:
        # Same random subsets across ROIs, paired within a replicate.
        controls = [list(weight(schedule, rng, True)) for _ in range(64)]
        for r in ROIS:
            maps = np.stack(
                [
                    np.stack([c[j] for c in controls]) @ x[:, grid[r]]
                    for j, x in enumerate(trials)
                ],
                axis=1,
            )
            scores = score(maps[:, :2], maps[:, 2:]).mean(0)
            rows.append(
                dict(
                    subject=s,
                    model="matched",
                    terms=24,
                    roi=r,
                    pooled_average=scores[0, 3],
                    pooled_difference=scores[0, 2],
                    independent_average=scores[1, 3],
                    independent_difference=scores[1, 2],
                )
            )
    return rows, cells


def report(group, d):
    endpoints = {"G": "difference", "D": "average"}
    data = {}
    for tag, col in endpoints.items():
        for method in ("pooled", "independent"):
            data[method + "_" + tag] = d.pivot(
                index="subject", columns="roi", values=method + "_" + col
            )
        data["change_" + tag] = data["pooled_" + tag] - data["independent_" + tag]
    for k in [
        "level2_G",
        "level2_D",
        "level2_act",
        "all_D",
        "lag1_D",
        "lag3_D",
        "G_inner",
        "cv_game",
        "diagonal_trend_affective",
        "diagonal_trend_informative",
        "diagonal_trend_difference",
    ]:
        if k in d and not d[k].isna().all():
            data[k] = d.pivot(index="subject", columns="roi", values=k)
    rows = []
    for k, w in data.items():
        check(w.notna().all().all(), "Missing cell")
        w["DS-VS"] = w.dorsal - w.ventral
        w["AH-PH"] = w.anterior - w.posterior
        w["str-hip"] = (w.ventral + w.dorsal - w.anterior - w.posterior) / 2
        family = []
        for r, x in w.items():
            rec = dict(group, metric=k, region=r, **interval(x))
            rows.append(rec)
            if r in ROIS:
                family.append(rec)
        for rec, p in zip(family, holm([u["p"] for u in family]), strict=True):
            rec["holm4"] = p
        if k.endswith("_G"):
            diff = (
                w[["ventral", "dorsal", "anterior"]].to_numpy()
                - w.posterior.to_numpy()[:, None]
            )
            n = len(diff)
            fstat = (
                (n - 3)
                * n
                / (3 * (n - 1))
                * diff.mean(0)
                @ np.linalg.solve(np.cov(diff.T), diff.mean(0))
            )
            rows.append(
                dict(
                    group,
                    metric=k,
                    region="omnibus",
                    n=n,
                    F=fstat,
                    df2=n - 3,
                    p=f.sf(fstat, 3, n - 3),
                )
            )
    return rows


def historical(a, out):
    archive = tsv(a / "rsa2/participants.tsv")
    config = js(a / "sim1/config.json")
    check(config["draws"] == 2000 and config["seed"] == 74921, "Wrong replay")
    replay = []
    for s in config["subjects"]:
        with np.load(a / "maps1" / f"{s}.npz") as maps:
            replay.extend(participant(s, maps))
    replay = pd.DataFrame(replay)
    keys = ["subject", "roi", "mask", "method", "model"]
    x, y = [
        frame.set_index(keys, verify_integrity=True).sort_index()
        for frame in [archive, replay]
    ]
    check(x.index.equals(y.index), "Archive identity")
    np.testing.assert_allclose(x, y, atol=1e-10)
    records = []
    for (name, mask), d in replay.groupby(["model", "mask"]):
        w = d.pivot(
            index=["subject", "roi"],
            columns="method",
            values=["average", "difference", "act"],
        )
        z = pd.DataFrame(
            dict(
                level2_G=w.difference.level2,
                level2_D=w.average.level2,
                level2_act=w.act.level2,
                pooled_average=w.average.pooled,
                pooled_difference=w.difference.pooled,
                independent_average=w.average.separate,
                independent_difference=w.difference.separate,
                all_D=w.average.all_pairs,
            )
        ).reset_index()
        records.extend(
            report(dict(sample="historical19", model=name, terms=0, mask=mask), z)
        )
    sims = np.stack([np.load(a / "sim1" / f"{s}.npy") for s in config["subjects"]])
    np.testing.assert_allclose(sims.mean(0), np.load(a / "sim1/cohort.npy"), atol=1e-12)
    from simulate_rsa import report as replay_report

    tbl = pd.DataFrame(replay_report(sims.mean(0)))
    np.testing.assert_allclose(
        tbl.iloc[:, 3:], tsv(a / "sim1/summary.tsv").iloc[:, 3:], atol=1e-10
    )
    tbl.to_csv(out / "old_replay.tsv", index=False, sep="\t")
    return records


def main():
    w, a, n = [Path(os.environ[k]) for k in ("W", "A", "N")]
    out = w / "export"
    groups = js(w / "groups.json")
    records = historical(a, out)
    print("archive verified")
    if not (w / "rsa.tsv").exists():
        jobs = [
            (i, s, w / "cache" / s, s in groups["screen19"])
            for i, s in enumerate(groups["all21"])
        ]
        with ProcessPoolExecutor(12) as pool:
            results = list(pool.map(worker, jobs))
        for j, name in [(1, "cells"), (0, "rsa")]:
            pd.DataFrame(r for part in results for r in part[j]).to_csv(
                w / f"{name}.tsv", sep="\t", index=False
            )
    d = tsv(w / "rsa.tsv")
    keys = ["model", "roi", "mode", "row", "col"]
    cells = tsv(w / "cells.tsv").groupby(keys).r.mean().sort_index()
    ref = tsv(n / "study19/expanded_cells.tsv").set_index(keys).r.sort_index()
    check(cells.index.equals(ref.index), "Cell keys")
    np.testing.assert_allclose(cells, ref, atol=2e-6)
    cells.to_csv(out / "cells.tsv", sep="\t")
    print("expanded cells checked", len(cells))
    for sample in ["screen19", "direct20", "all21"]:
        selected = d[d.subject.isin(groups[sample])]
        for (model, terms), g in selected.groupby(["model", "terms"]):
            if model == "matched" and sample != "screen19":
                continue
            records.extend(
                report(
                    dict(sample=sample, model=model, terms=terms, mask="four_runs"), g
                )
            )
        if sample == "all21":
            continue
        root = n / ("study19" if sample == "screen19" else "results")
        for terms, label in [(6, "standard"), (24, "expanded")]:
            ref = tsv(root / (label + "_rsa.tsv"))
            for row in ref[ref.roi.isin(REGS)].itertuples():
                values = selected[
                    (selected.terms == terms)
                    & (selected.model == row.model)
                    & (selected.roi == row.roi)
                ]
                est = interval(values[f"{row.mode}_{row.metric}"])
                np.testing.assert_allclose(
                    [row.mean, row.low, row.high],
                    [est[k] for k in ("mean", "low", "high")],
                    atol=2e-6,
                )
            if terms == 6:
                for row in tsv(root / "regions.tsv").query("model=='rsa'").itertuples():
                    if row.roi in REGS:
                        values = selected[
                            (selected.terms == 6)
                            & (selected.model == "programmed")
                            & (selected.roi == row.roi)
                        ]
                        np.testing.assert_allclose(
                            row.mean, values[row.metric].mean(), atol=2e-6
                        )
            else:
                for row in tsv(root / "expanded_trends.tsv").itertuples():
                    values = selected[
                        (selected.terms == 24)
                        & (selected.model == row.model)
                        & (selected.roi == row.roi)
                    ]
                    np.testing.assert_allclose(
                        row.mean, values["diagonal_trend_" + row.task].mean(), atol=2e-6
                    )
    pd.DataFrame(records).to_csv(out / "rsa.tsv", index=False, sep="\t")
    print("verified six-term lineage and expanded estimates")


if __name__ == "__main__":
    main()
