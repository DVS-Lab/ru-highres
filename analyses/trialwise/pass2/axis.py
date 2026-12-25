"""Conditional cross-game neural nulls. Outcomes, choices and all run histories stay fixed."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
from scipy import fft

from geometry import operating
from manuscript_stats import tsv
from prepare import js
from recovery import fixed_gls
from simulate_rsa import phases
from transfer import ICT, KEYS, targets_for, folds, summaries, centered, unit

WEAK = "--weak" in sys.argv

SCENARIOS = [("noise", 0.0)] + [
    (m, k)
    for m in (
        "probability",
        "updating",
        "axis",
        "prior",
        "same",
        "independent",
        "orthogonalized",
    )
    for k in (0.025, 0.05, 0.10)
]
METRICS = ["P", "U", "T", "axis", "orthogonal", "P_net", "U_net"]
if WEAK:
    SCENARIOS = [
        (m, k)
        for m in ("probability", "updating", "axis", "prior", "same", "independent")
        for k in (0.01, 0.015)
    ]


def experiment(job):
    idx, folder, out, draws = job
    dest = out / f"axis{idx}.npy"
    if dest.exists():
        return
    rng = np.random.default_rng([261226, idx])
    grid = np.load(folder / "regions.npz")
    events = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    labs = {k: targets_for(v, k[0])[0] for k, v in events.items()}
    maps = {}
    # One fixed spatial pattern per person and ROI; alternative patterns orthogonal.
    for r, roi in enumerate(["ventral", "anterior"]):
        mask = grid[roi]
        p = int(mask.sum())
        q = np.linalg.qr(centered(rng.normal(size=(2, p))).T)[0].T * np.sqrt(p)
        for k in KEYS:
            with np.load(folder / f"{k[0]}_{k[1]}_fit.npz") as fit:
                w, e, _, _, _ = fixed_gls(fit["x"], fit["y"][:, mask].astype(float))
            w = w[: len(events[k])]
            power = np.mean(abs(fft.fft(centered(e), axis=0)) ** 2, axis=1)
            scale = np.sqrt((abs(fft.fft(w)) ** 2 @ power).mean() / len(e) ** 2)
            maps[r, k] = fft.rfft(w), e / scale, q
    alt = dict(labs)
    for i in (1, 2):
        k = ICT, i
        y, proj = labs[k]
        # Counterfactual target coupling; same residual subspace, orthogonal second target.
        z = y.copy()
        z[:, 1] = unit(y[:, 1] - y[:, 0] * (y[:, 0] @ y[:, 1]))
        z[:, 2], z[:, 3] = unit(z[:, 0] - z[:, 1]), unit(z[:, 0] + z[:, 1])
        z[:, 4:6] = z[:, :2]
        p = proj.copy()
        for h in [0, 1]:
            p[4 + h] = p[0] - np.outer(z[:, 1 - h], z[:, 1 - h])
        alt[k] = z, p
    scores = np.empty((len(SCENARIOS), draws, 2, 3, len(METRICS)))
    within = np.empty((len(SCENARIOS), draws, 2, 3))
    for start in range(0, draws, 16):
        stop = min(draws, start + 16)
        # Same phase per voxel, including across ROIs, independent across runs.
        z = {k: phases(rng, stop - start, 326) for k in KEYS}
        for r in (0, 1):
            noise = {}
            for k in KEYS:
                wh, e, q = maps[r, k]
                proj = fft.irfft(wh[None] * z[k][:, None, :].conj(), n=len(e))
                noise[k] = centered(proj @ e)
            for j, (model, amplitude) in enumerate(SCENARIOS):
                x = {}
                for k in KEYS:
                    y, p = labs[k]
                    target = y[:, 0]
                    orient = 1
                    spatial = q[0]
                    if k[0] == ICT:
                        orient = 1 if r == 0 or model == "same" else -1
                        if model == "updating":
                            target = -y[:, 1]
                        if model in ("axis", "same", "independent"):
                            target = y[:, 2]
                        if model == "prior":
                            target = unit(p[0] @ events[k].p_prior.to_numpy())
                        if model == "independent":
                            spatial = q[1]
                    x[k] = noise[k] + amplitude * orient * np.sqrt(len(y)) * np.outer(
                        target, spatial
                    )
                values = summaries(folds(x, alt if model == "orthogonalized" else labs))
                if WEAK:
                    a, b = folds(x, labs, within=True)
                    within[j, start:stop, r] = np.concatenate([a, b[:, :2]], axis=1)
                scores[j, start:stop, r] = np.concatenate(
                    [
                        values[:, :, :2],
                        (values[:, :, 0] - values[:, :, 1])[:, :, None],
                        values[:, :, 2:6],
                    ],
                    axis=2,
                )
    if not np.isfinite(scores).all():
        raise ValueError("Undefined score")
    if WEAK:
        np.save(dest.with_suffix(".within.npy"), within)
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, scores)
    tmp.replace(dest)


def main():
    root = Path(os.environ["W"])
    cohort = js(root / "groups.json")["screen19"]
    pilot = "--pilot" in sys.argv
    out = root / ("axis-pilot" if pilot else "axis-weak" if WEAK else "axis")
    out.mkdir(exist_ok=True)
    jobs = [
        (i, root / "cache" / s, out, 16 if pilot else 500 if WEAK else 2000)
        for i, s in enumerate(cohort)
    ]
    if pilot:
        jobs = jobs[:2]
    with ProcessPoolExecutor(max_workers=19) as pool:
        for i, _ in enumerate(pool.map(experiment, jobs)):
            print("scored", i + 1, flush=True)
    if pilot:
        return
    values = np.stack(
        [np.load(out / f"axis{i}.npy") for i in range(len(jobs))], axis=-1
    )
    d = tsv(root / "export/transfer.tsv").query(
        "group=='screen19' and model==24 and spec=='primary'"
    )
    d = d.set_index(["roi", "direction", "metric"])
    rows = []
    for j, (model, amp) in enumerate(SCENARIOS):
        for roi, frame in zip(
            ["ventral", "anterior", "ventral-anterior"],
            [values[j, :, 0], values[j, :, 1], values[j, :, 0] - values[j, :, 1]],
            strict=True,
        ):
            for direction, y in zip(
                ["ACT", "ICT", "both"], frame.transpose(1, 0, 2, 3), strict=True
            ):
                for m, score in zip(METRICS, y.transpose(1, 0, 2), strict=True):
                    observed = d.loc[roi, direction, "common" if m == "axis" else m][
                        "mean"
                    ]
                    group = score.mean(-1)
                    stats = operating(score, 0.0)
                    # No known nonzero target in correlation units.
                    for k in ["truth", "coverage", "bias", "wrong_sign"]:
                        del stats[k]
                    rows.append(
                        dict(
                            model=model,
                            amplitude=amp,
                            roi=roi,
                            direction=direction,
                            metric=m,
                            observed=observed,
                            q025=np.quantile(group, 0.025),
                            q975=np.quantile(group, 0.975),
                            extreme=int(np.sum(abs(group) >= abs(observed))),
                            **stats,
                        )
                    )
    if WEAK:
        within = np.stack(
            [np.load(out / f"axis{i}.within.npy") for i in range(len(jobs))], axis=-1
        )
        q = tsv(root / "export/quality.tsv").set_index(["roi", "metric"])
        check = []
        for j, (model, amp) in enumerate(SCENARIOS):
            a = values[j, :, :, 2, :2].reshape(500, 4, 19)
            b = within[j].reshape(500, 6, 19)
            names = [(r, k) for r in ["ventral", "anterior"] for k in ["P", "U"]]
            info = [
                (r, k)
                for r in ["ventral", "anterior"]
                for k in ["within_ACT", "within_P", "within_U"]
            ]
            obs = np.array(
                [d.loc[r, "both", k]["mean"] for r, k in names]
                + [q.loc[r, k]["mean"] for r, k in info]
            )
            mat = np.concatenate([a, b], axis=1).mean(-1)
            for (r, k), z, y in zip(names + info, mat.T, obs, strict=True):
                check.append(
                    dict(
                        model=model,
                        amplitude=amp,
                        roi=r,
                        metric=k,
                        observed=y,
                        mean=z.mean(),
                        low=np.quantile(z, 0.025),
                        high=np.quantile(z, 0.975),
                    )
                )
            # Relative joint misfit to a fully specified generator, not a fitted-model p value.
            for size in (4, 10):
                z = mat[:, :size]
                center = z.mean(0)
                inv = np.linalg.pinv(np.cov(z.T))

                def dist(y):
                    return (((y - center) @ inv) * (y - center)).sum(-1)

                ref = dist(obs[:size])
                check.append(
                    dict(
                        model=model,
                        amplitude=amp,
                        roi="joint",
                        metric=f"distance{size}",
                        observed=ref,
                        mean=dist(z).mean(),
                        tail=(1 + np.sum(dist(z) >= ref)) / 501,
                    )
                )
        pd.DataFrame(check).to_csv(root / "export/joint.tsv", sep="\t", index=False)
    pd.DataFrame(rows).to_csv(
        root / "export" / ("weak_axis.tsv" if WEAK else "axis.tsv"),
        sep="\t",
        index=False,
    )


if __name__ == "__main__":
    main()
