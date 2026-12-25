"""Feedback overlap, independent-run geometry and adjusted continuous associations."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import t

from consistency import levels, weight
from cross_task import partial_r
from feedback import check
from manuscript_stats import tsv, interval, holm
from prepare import digest, js
from searchlight import label_set, predict
from transfer import KEYS, REGS, ROIS, A, ICT, contrasts, centered, targets_for

PRIMARY = ["points", "programmed", "experienced", "surprise_bits", "shift_pp"]


def inverse(x, residual, shrink=0.5):
    """Apply inverse of (1-lambda)S+lambda diag(S) without a voxels-squared array."""
    var = (residual**2).sum(0)
    check((var > 0).all(), "Zero noise variance")
    z = x / (shrink * var)
    if shrink == 1:
        return z
    a = np.sqrt(1 - shrink) * residual
    b = a / (shrink * var)
    return z - solve(np.eye(len(a)) + b @ a.T, a @ z.T, assume_a="pos").T @ b


def kernel(early, late, residuals, method):
    if method == "raw":
        return early @ late.T / early.shape[1]
    shrink = 1 if method == "diag" else 0.5
    return (
        inverse(early, residuals[0], shrink) @ late.T
        + early @ inverse(late, residuals[1], shrink).T
    ) / (2 * early.shape[1])


def labels(folder):
    values = {}
    for task, i in KEYS:
        e = tsv(folder / f"{task}_{i}.tsv")
        if task == A:
            names = ["points"]
        else:
            # Chosen-deck frequency among previously observed draws only.
            count = np.rint(e.p_prior * (e.exposure + 4) - 1)
            np.testing.assert_allclose(e.p_prior, (count + 1) / (e.exposure + 4))
            e["experienced"] = np.where(
                e.exposure > 0, count / e.exposure.clip(lower=1), 0.25
            )
            names = PRIMARY[1:] + ["p_prior", "update_bits"]
        y, p, _ = label_set(e, task, names)
        if task == ICT:
            (z, q), _ = targets_for(e, task)
            y = np.column_stack([y, z[:, 2:8]])
            p = np.concatenate([p, q[2:8]])
            names = names + [
                "axis",
                "orthogonal",
                "P_net",
                "U_net",
                "P_strict",
                "U_strict",
            ]
        values[task, i] = (y, p, names)
    return values


def noise(folder, base, sub, grid):
    parts = []
    hashes = []
    for tsk, i in KEYS:
        root = base / sub / f"{tsk}_{i}.feat"
        mean = nib.load(root / "mean_func.nii.gz")
        xyz = np.rint(grid["xyz"] / mean.header.get_zooms()[:3]).astype(int)
        check(len(np.unique(xyz, axis=0)) == len(xyz), "Duplicate voxel")
        idx = tuple(xyz.T)
        values = mean.get_fdata()[idx]
        f = root / "stats/res4d.nii.gz"
        img = nib.load(f)
        np.testing.assert_allclose(img.affine, mean.affine, atol=1e-5)
        # Verify saved PSC map indexing by re-extracting one original PE.
        beta = nib.load(root / "stats/pe1.nii.gz").get_fdata()[idx] * 100 / values
        np.testing.assert_allclose(
            beta, np.load(folder / f"{tsk}_{i}_24.npy")[0], atol=2e-5
        )
        df = float((root / "stats/dof").read_text())
        residual = img.get_fdata(dtype=np.float32)[idx].T * (100 / values)
        parts.append((residual - residual.mean(0)) / np.sqrt(2 * df))
        hashes.append(digest(f))
    return parts, hashes


def measure(x, r, labels, weights, matched):
    result = {}
    by_run = []
    for j, key in enumerate(KEYS):
        task, i = key
        alt = task, 3 - i
        y, p, names = labels[key]
        fit = centered(x[key])
        test = centered(x[alt])
        z, q, _ = labels[alt]
        pred = predict(fit[None], test[None], y, np.array([fit.shape[-1]]))
        score = partial_r(pred, z, q)[0]
        mean = partial_r(x[key].mean(-1)[None, :, None], y, p)[0]
        for k, name in enumerate(names):
            for m, val in [("within", score[k]), ("univariate", mean[k])]:
                label = m + "_" + name
                result[label] = result.get(label, 0) + val / 2
        # Eight levels, task means and continuous slope maps per half.
        by_run.append(
            np.vstack(
                [weights[j] @ x[key], x[key].mean(0), y.T @ x[key] / np.sqrt(len(y))]
            )
        )
    n = by_run[0].shape[0]
    early, late = [np.vstack([by_run[j], by_run[j + 2]]) for j in (0, 1)]
    a, b = 4, n + 4
    result["act"] = early[a].mean() / 2 + late[a].mean() / 2
    result["ict"] = early[b].mean() / 2 + late[b].mean() / 2
    result["mean_difference"] = result["act"] - result["ict"]
    result["cv_mean"] = (early[a] - early[b]).mean() * (late[a] - late[b]).mean()
    for center in [True, False]:
        for mode in ("raw", "diag", "shrink"):
            u, v = (centered(early), centered(late)) if center else (early, late)
            g = kernel(u, v, r, mode)
            prefix = mode + ("_centered_" if center else "_full_")

            def bilinear(i, j):
                return (g[i, j] + g[j, i]) / 2

            result[prefix + "task"] = g[a, a] + g[b, b] - 2 * bilinear(a, b)
            result[prefix + "shared"] = bilinear(a, b)
            result[prefix + "ACT"] = g[a, a]
            result[prefix + "ICT"] = g[b, b]
            idx = np.r_[0:4, n : n + 4]
            levels = g[np.ix_(idx, idx)]
            change = np.repeat([1.0, -1.0], 4) / 4
            result[prefix + "balanced"] = change @ levels @ change
            if mode == "shrink" and center:
                dist = np.diag(levels)[:, None] + np.diag(levels) - levels - levels.T
                tri = np.triu_indices(4, 1)
                for i, j in zip(*np.triu_indices(8, 1), strict=True):
                    result[f"pair_{i}_{j}"] = dist[i, j]
                result["spread_ACT"] = dist[:4, :4][tri].mean()
                result["spread_ICT"] = dist[4:, 4:][tri].mean()
                result["spread_difference"] = (
                    result["spread_ACT"] - result["spread_ICT"]
                )
                result["slope_points"] = g[a + 1, a + 1]
                for k, name in enumerate(labels[ICT, 1][2]):
                    result["slope_" + name] = g[b + 1 + k, b + 1 + k]
                    result["alignment_" + name] = bilinear(a + 1, b + 1 + k)
                result["alignment_T"] = (
                    result["alignment_programmed"] - result["alignment_shift_pp"]
                )
    result["cross_mean"] = 0.5 * (
        early[a].mean() * late[b].mean() + early[b].mean() * late[a].mean()
    )
    np.testing.assert_allclose(
        result["raw_full_task"],
        result["raw_centered_task"] + result["cv_mean"],
        atol=1e-8,
    )
    if matched:
        # Repeat fixed-size subsampling of all levels before estimating distance.
        halves = []
        for h in (0, 1):
            z = []
            for j in (h, h + 2):
                op = np.stack([c[j].mean(0) for c in matched])
                z.append(op @ x[KEYS[j]])
            halves.append(centered(z[0] - z[1]))
        result["matched"] = kernel(*halves, r, "shrink").diagonal().mean()
    return result


def person(job):
    idx, sub, folder, base, out = job
    dest = out / f"{idx}.tsv"
    if dest.exists():
        return idx
    grid = np.load(folder / "regions.npz")
    residuals, hashes = noise(folder, base, sub, grid)
    labs = labels(folder)
    rng = np.random.default_rng([261227, 41, idx])
    lab = levels(folder)
    weights = list(weight(lab, rng))
    matched = [list(weight(lab, rng, True)) for _ in range(64)]
    records = []
    for roi in REGS:
        mask = grid[roi]
        r = [
            np.vstack([residuals[j][:, mask], residuals[j + 2][:, mask]])
            for j in (0, 1)
        ]
        for terms in (6, 24):
            x = {
                k: np.load(folder / f"{k[0]}_{k[1]}_{terms}.npy")[:, mask] for k in KEYS
            }
            values = measure(x, r, labs, weights, matched if terms == 24 else [])
            records.append(dict(subject=sub, roi=roi, terms=terms, **values))
    (out / f"{idx}.hash").write_text("\n".join(hashes))
    tmp = dest.with_suffix(".tmp")
    pd.DataFrame(records).to_csv(tmp, sep="\t", index=False)
    tmp.replace(dest)
    return idx


def aggregate(frame, groups, w):
    out = w / "export"
    rows = []
    for group in ["screen19", "direct20", "all21"]:
        for terms in (24, 6):
            d = frame[frame.subject.isin(groups[group]) & (frame.terms == terms)]
            fields = d.drop(columns=["subject", "roi", "terms"]).dropna(
                axis=1, how="all"
            )
            for k in fields:
                data = d.pivot(index="subject", columns="roi", values=k)
                check(
                    len(data) == len(groups[group]) and data.notna().all().all(),
                    "Roster mismatch",
                )
                if not k.startswith("pair_"):
                    data = contrasts(data)
                for roi, x in data.items():
                    rows.append(
                        dict(group=group, model=terms, metric=k, roi=roi, **interval(x))
                    )
    z = pd.DataFrame(rows)
    screen = z.query("group=='screen19' and model==24")
    ref = tsv(w / "export/quality.tsv")
    for k, name in zip(
        ["ACT", "P", "U"], ["points", "programmed", "shift_pp"], strict=True
    ):
        for roi in REGS:
            x = ref[(ref.metric == "within_" + k) & (ref.roi == roi)]["mean"].item()
            y = screen[(screen.metric == "within_" + name) & (screen.roi == roi)][
                "mean"
            ].item()
            np.testing.assert_allclose(x, y, atol=1e-8)
    root = Path(os.environ["N"]) / "study19"
    activation = tsv(root / "activation.tsv")
    for a in activation.itertuples():
        if a.roi not in ROIS or a.metric not in PRIMARY:
            continue
        v = z[
            (z.group == "screen19")
            & (z.model == (24 if a.model == "motion24" else 6))
            & (z.roi == a.roi)
            & (z.metric == "univariate_" + a.metric)
        ]
        np.testing.assert_allclose(a.mean, v["mean"].item(), atol=2e-6)
    for (group, m), d in z[z.roi.isin(ROIS)].groupby(["group", "model"]):
        for k, values in d.groupby("metric"):
            z.loc[values.index, "holm4"] = holm(values.p.to_numpy())
        for prefix in ("within_", "slope_", "univariate_"):
            values = d[d.metric.isin([prefix + x for x in PRIMARY])]
            check(len(values) == 20, "Within family")
            z.loc[values.index, "holm20"] = holm(values.p.to_numpy())
        overlap = d[d.metric.isin(["act", "ict"])].copy()
        overlap["one"] = t.sf(overlap.t, overlap.n - 1)
        p = overlap.groupby("roi").one.max()
        for roi, a, b in zip(p.index, p, holm(p.to_numpy()), strict=True):
            loc = overlap.index[overlap.roi == roi]
            z.loc[loc, "overlap"] = a
            z.loc[loc, "overlap4"] = b
    z.to_csv(out / "reward.tsv", index=False, sep="\t")
    tsv(root / "update.tsv").to_csv(out / "stay_update.tsv", index=False, sep="\t")


if __name__ == "__main__":
    w, v, e = [Path(os.environ[k]) for k in ("W", "V", "E")]
    out = w / "reward"
    out.mkdir(exist_ok=True)
    groups = js(w / "groups.json")
    jobs = [
        (j, s, w / "cache" / s, (v if s in groups["archive"] else e) / "film24", out)
        for j, s in enumerate(groups["all21"])
    ]
    pilot = "--pilot" in sys.argv
    with ProcessPoolExecutor(1 if pilot else 7) as pool:
        for j in pool.map(person, jobs[:1] if pilot else jobs):
            print("checked", j, flush=True)
    if not pilot:
        aggregate(
            pd.concat([tsv(out / f"{j}.tsv") for j in range(len(jobs))]), groups, w
        )
