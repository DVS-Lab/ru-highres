"""Matched transfer: nuisance-adjusted targets, spatial support and individual folds."""

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cross_task import partial_r
from feedback import TASKS, check
from information_levels import add_frequency
from manuscript_stats import tsv, interval, holm
from prepare import js
from searchlight import label_set, predict
from spatial_pooling import OFFSETS, pooling, ROIS

A, ICT = TASKS
KEYS = list(product(TASKS, (1, 2)))
REGS = (*ROIS, "V1V2")
PAIRS = list(combinations(ROIS, 2))


def unit(x):
    norm = np.linalg.norm(x)
    check(norm > 1e-8, "Unidentified direction")
    return x / norm


def targets_for(rows, task):
    if task == A:
        y, p, _ = label_set(rows, task, ["points"])
        return (y, p), {}
    rows = add_frequency(rows)
    names = ["programmed", "shift_pp", "surprise_bits"]
    y, p, retained = label_set(rows, task, names)
    np.testing.assert_allclose(p[0], p[1], atol=1e-9)
    np.testing.assert_allclose(p[0], p[2], atol=1e-9)
    np.testing.assert_allclose(rows.surprise_bits, -np.log2(rows.p_prior))
    prob, shift, surp = y.T
    r = prob @ shift
    vals = np.array([1 - r, 1 + r]) / 2
    raw = rows[names].corr().values
    diag = dict(
        trials=len(y),
        raw=raw[0, 1],
        adjusted=r,
        unique_fraction=1 - r * r,
        condition=np.linalg.cond(y[:, :2]),
        rank_eff=np.exp(-vals @ np.log(vals)),
        axes_share=vals[0],
        df=np.trace(p[0]),
        prob_surprise=prob @ surp,
        shift_surprise=shift @ surp,
        **retained,
    )
    axes = [prob, shift, unit(prob - shift), unit(prob + shift)]
    proj = [p[0]] * 4
    # Symmetric residualization; use matching held-run partial correlations.
    for extra in [False, True]:
        for a, b, name in [(prob, shift, "P"), (shift, prob, "U")]:
            z = np.column_stack([b, surp]) if extra else b[:, None]
            q = p[0] - z @ np.linalg.pinv(z)
            residual = q @ a
            diag[name + ("_net_surprise" if extra else "_net")] = residual @ residual
            axes.append(unit(residual))
            proj.append(q)
    return (np.column_stack(axes), np.stack(proj)), diag


def centered(x):
    return x - x.mean(axis=-1, keepdims=True)


def folds(x, labs, multiplier=1, within=False):
    """Batch dimension may represent multiple masks or simulated data."""
    result = []
    for task, other in ((A, ICT), (ICT, A)):
        target = task if within else other
        for i in [1, 2]:
            source = x[task, i]
            train = labs[task, i][0]
            for j in [1, 2]:
                if within and i == j:
                    continue
                y, p = labs[target, j]
                scores = predict(
                    source,
                    x[target, j],
                    train,
                    np.full(len(source), multiplier * source.shape[-1]),
                )
                result.append(partial_r(scores, y, p))
    if within:
        return np.mean(result[:2], 0), np.mean(result[2:], 0)
    return np.stack(result, 1)


def summaries(z):
    return np.stack([z[:, :4].mean(1), z[:, 4:].mean(1), z.mean(1)], 1)


def records(sub, roi, model, spec, z):
    for direction, row in zip(("ACT", "ICT", "both"), z, strict=True):
        yield dict(
            subject=sub,
            roi=roi,
            model=model,
            spec=spec,
            direction=direction,
            P=row[0],
            U=row[1],
            T=row[0] - row[1],
            common=row[2],
            orthogonal=row[3],
            P_net=row[4],
            U_net=row[5],
            P_strict=row[6],
            U_strict=row[7],
        )


def person(job):
    sub, folder, screen, idx = job
    rng = np.random.default_rng([261227, idx])
    grid = np.load(folder / "regions.npz")
    labs = {}
    diag = []
    for task, i in KEYS:
        rows = tsv(folder / f"{task}_{i}.tsv")
        labs[task, i], stats = targets_for(rows, task)
        if stats:
            diag.append(dict(subject=sub, run=i, **stats))
    scores = []
    saved = []
    checks = []
    k = min(grid[r].sum() for r in ROIS)
    for model in [6, 24]:
        arrays = {
            key: np.load(folder / f"{key[0]}_{key[1]}_{model}.npy") for key in KEYS
        }
        for roi in REGS:
            mask = grid[roi]
            x = {key: centered(a[:, mask])[None] for key, a in arrays.items()}
            raw = folds(x, labs)
            scores.extend(records(sub, roi, model, "primary", summaries(raw)[0]))
            for z, (source, i, j) in zip(
                raw[0], product(("ACT", "ICT"), (1, 2), (1, 2)), strict=True
            ):
                saved.append(
                    dict(
                        subject=sub,
                        roi=roi,
                        model=model,
                        source=source,
                        i=i,
                        j=j,
                        P=z[0],
                        U=z[1],
                    )
                )
            if not screen or model != 24:
                continue
            points, letters = folds(x, labs, within=True)
            slopes = [labs[ICT, i][0][:, :2].T @ x[ICT, i][0] for i in (1, 2)]
            gram = [a[0] @ a[0].T for a in x.values()]
            checks.append(
                dict(
                    subject=sub,
                    roi=roi,
                    voxels=int(mask.sum()),
                    matched=k,
                    dimension=np.mean([np.trace(g) ** 2 / (g * g).sum() for g in gram]),
                    within_ACT=points.item(),
                    within_P=letters[0, 0],
                    within_U=letters[0, 1],
                    within_Pnet=letters[0, 4],
                    within_Unet=letters[0, 5],
                    reliable_P=np.corrcoef(slopes[0][0], slopes[1][0])[0, 1],
                    reliable_U=np.corrcoef(slopes[0][1], slopes[1][1])[0, 1],
                )
            )
            for m in [0.25, 4]:
                scores.extend(
                    records(
                        sub, roi, model, f"ridge_{m}", summaries(folds(x, labs, m))[0]
                    )
                )
            indices = [rng.choice(mask.sum(), k, replace=False) for _ in range(16)]
            matched = {
                key: centered(np.stack([a[0][:, ii] for ii in indices]))
                for key, a in x.items()
            }
            scores.extend(
                records(
                    sub, roi, model, "matched", summaries(folds(matched, labs)).mean(0)
                )
            )
            if roi in ROIS:
                for width in [2, 3]:
                    ops = [
                        pooling(grid["xyz"][mask], width, offset) for offset in OFFSETS
                    ]
                    pooled = {
                        key: np.stack([op(a[0]) for op in ops]) for key, a in x.items()
                    }
                    for m in [1, 0.25, 4]:
                        z = summaries(folds(pooled, labs, m)).mean(0)
                        scores.extend(records(sub, roi, model, f"pooled{width}_{m}", z))
    return scores, saved, diag, checks


def contrasts(w):
    w = w.copy()
    for a, b in PAIRS:
        w[a + "-" + b] = w[a] - w[b]
    w["str-hip"] = (w.ventral + w.dorsal - w.anterior - w.posterior) / 2
    if "V1V2" in w:
        w["ventral-V1V2"] = w.ventral - w.V1V2
        w["anterior-V1V2"] = w.anterior - w.V1V2
    return w


def robust(x):
    x = np.asarray(x)
    n = len(x)
    means = (x.sum() - x) / (n - 1)
    count = 0
    for start in range(0, 2**n, 8192):
        ids = np.arange(start, min(2**n, start + 8192))[:, None]
        flips = 2 * ((ids >> np.arange(n)) % 2) - 1
        count += np.sum(abs(flips @ x / n) >= abs(x.mean()) - 1e-12)
    return dict(
        **interval(x), loo_min=means.min(), loo_max=means.max(), signflip=count / (2**n)
    )


def aggregate(scores, groups):
    rows = []
    metrics = [
        "P",
        "U",
        "T",
        "common",
        "orthogonal",
        "P_net",
        "U_net",
        "P_strict",
        "U_strict",
    ]
    for group in ["screen19", "direct20", "all21"]:
        sample = scores[scores.subject.isin(groups[group])]
        if group != "screen19":
            sample = sample.query("spec=='primary'")
        for (spec, model, direction), d in sample.groupby(
            ["spec", "model", "direction"]
        ):
            wide = {
                k: contrasts(d.pivot(index="subject", columns="roi", values=k))
                for k in metrics
            }
            check(len(wide["P"]) == len(groups[group]), "Unmatched sample")
            for metric, w in wide.items():
                family = []
                for roi, x in w.items():
                    rec = dict(
                        group=group,
                        model=model,
                        spec=spec,
                        direction=direction,
                        roi=roi,
                        metric=metric,
                        covariance=wide["P"][roi].cov(wide["U"][roi]),
                        **interval(x),
                    )
                    rows.append(rec)
                    if roi in [a + "-" + b for a, b in PAIRS]:
                        family.append(rec)
                for rec, p in zip(family, holm([r["p"] for r in family]), strict=True):
                    rec["holm6"] = p
    table = pd.DataFrame(rows)
    for names in [["P_net", "U_net"], ["P_strict", "U_strict"]]:
        select = table.metric.isin(names)
        table.loc[select, "holm2"] = (
            table.loc[select]
            .groupby(["group", "model", "spec", "direction", "roi"])
            .p.transform(lambda x: holm(x.to_numpy()))
        )
    return table


def main():
    w, e, n, f = [Path(os.environ[k]) for k in ("W", "E", "N", "F")]
    out = w / "export"
    groups = js(w / "groups.json")
    use = groups["screen19"]
    if not (w / "transfer.tsv").exists():
        jobs = [
            (s, w / "cache" / s, s in use, i) for i, s in enumerate(groups["all21"])
        ]
        with ProcessPoolExecutor(12) as pool:
            allrows = list(pool.map(person, jobs))
        for j, key in [(1, "folds"), (2, "target"), (3, "quality"), (0, "transfer")]:
            pd.DataFrame(row for part in allrows for row in part[j]).to_csv(
                w / (key + ".tsv"), sep="\t", index=False
            )
    data = tsv(w / "transfer.tsv")
    d = data.query("spec=='primary' and roi!='V1V2'").copy()
    d["train"] = d.direction.replace({"ACT": A, "ICT": ICT})
    old = tsv(e / "paired/transfer_participants.tsv")
    old["model"] = old.model.map({"standard": 6, "motion24": 24})
    keys = ["subject", "train", "model", "roi"]
    old = old.set_index(keys, verify_integrity=True).sort_index()
    now = d.set_index(keys, verify_integrity=True).sort_index()
    check(now.index.equals(old.index), "Reference missing keys")
    np.testing.assert_allclose(
        now[["P", "U", "T"]],
        old[["programmed", "shift_pp", "programmed_minus_shift"]],
        atol=2e-6,
        rtol=0,
    )
    print("paired transfer rows checked", len(now))
    screen = data[data.subject.isin(use)].query("direction=='both' and model==24")
    spatial = tsv(f / "pooling01/participants.tsv")
    wide = screen.query("spec=='primary'").pivot(
        index="subject", columns="roi", values="T"
    )
    core = contrasts(wide)
    audit = [dict(contrast="VS-AH", **robust(core["ventral-anterior"]))]
    for name, spec in [
        ("unpooled", "primary"),
        ("pooled_2", "pooled2_1"),
        ("pooled_3", "pooled3_1"),
    ]:
        comp = (
            screen[(screen.spec == spec) & screen.roi.isin(ROIS)]
            .set_index(["subject", "roi"])
            .sort_index()
        )
        ref = spatial[spatial.scale == name].set_index(["subject", "roi"]).sort_index()
        check(comp.index.equals(ref.index), "Spatial sample")
        np.testing.assert_allclose(
            comp[["P", "U", "T"]],
            ref[["programmed", "shift_pp", "programmed_minus_shift"]],
            atol=2e-6,
            rtol=0,
        )
        if spec != "primary":
            audit.append(
                dict(
                    contrast="VS-DS_change_" + name,
                    **robust(
                        core["ventral-dorsal"]
                        - contrasts(comp["T"].unstack())["ventral-dorsal"]
                    ),
                )
            )
    s = tsv(f / "pooling01/summary.tsv")
    s = s[s.scale.str.startswith("unpooled_minus")].copy()
    check(len(s) == 98, "Width family")
    s["holm98"] = holm(s.p.to_numpy())
    s["holm14"] = s.groupby("metric").p.transform(lambda x: holm(x.to_numpy()))
    s.to_csv(out / "scale.tsv", sep="\t", index=False)
    pd.DataFrame(audit).to_csv(out / "influence.tsv", sep="\t", index=False)
    targets = tsv(w / "target.tsv")
    a = targets[targets.subject.isin(use)].drop(columns=["subject", "run"])
    stats = a.describe().T
    stats["negative"] = (a < 0).sum()
    stats.to_csv(out / "targets.tsv", sep="\t", index_label="metric")
    info = tsv(w / "quality.tsv")
    qc = tsv(w / "audit.tsv").groupby("subject").mean(numeric_only=True)
    quality = []
    for r, u in info.groupby("roi"):
        u = u.drop(columns="roi").set_index("subject").sort_index()
        u["coverage"] = qc[r]
        if r != "V1V2":
            u["tsnr"] = qc[r + "_tsnr"]
        for key in u:
            quality.append(dict(roi=r, metric=key, **interval(u[key])))
        if r == "ventral":
            vs = u
        if r == "anterior":
            ah = u
    for key in vs:
        delta = vs[key] - ah[key]
        if key == "matched":
            continue
        r, p = spearmanr(delta, core["ventral-anterior"])
        quality.append(
            dict(roi="VS-AH", metric=key, rho_T=r, rho_p=p, **interval(delta))
        )
    pd.DataFrame(quality).to_csv(out / "quality.tsv", sep="\t", index=False)
    aggregate(data, groups).to_csv(out / "transfer.tsv", sep="\t", index=False)
    print("verified spatial and transfer scores")


if __name__ == "__main__":
    main()
