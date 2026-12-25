"""Compare disjoint-run slope alignments under stable and changing spatial codes."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft
from scipy.stats import trim_mean

from bridge import FOCAL, PAIRS
from feedback import check
from manuscript_stats import interval, tsv
from prepare import js
from recovery import fixed_gls
from simulate_rsa import phases
from transfer import A, ICT, KEYS, centered, targets_for

CASES = [("noise", 0.0)] + [
    (m, a) for m in ("fixed", "reset", "gradual") for a in (0.010, 0.015)
]


def metrics(within, cross, act_first):
    a, b, c, d = cross
    same, opposing = (a + d) / 2, (b + c) / 2
    mid, far = (c, b) if act_first else (b, c)
    return dict(
        within=within,
        cross=(same + opposing) / 2,
        same=same,
        opposing=opposing,
        gap=within - (same + opposing) / 2,
        shift=same - opposing,
        midpoint=mid,
        distant=far,
        matched_lag=same - mid,
    )


def templates(q, mode):
    if mode == "fixed":
        return [q[0]] * 4
    if mode == "reset":
        return [q[0], q[0], q[1], q[1]]
    check(mode == "gradual", "Invalid pattern")
    seq = [q[0]]
    for direction in q[1:]:
        seq.append(0.5 * seq[-1] + np.sqrt(0.75) * direction)
    return seq


def person(job):
    idx, folder, draws = job
    rng = np.random.default_rng([261228, idx])
    info = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    scan = {k: int(frame.scan.iloc[0]) - 1 for k, frame in info.items()}
    check(
        sorted(scan.values()) == [0, 1, 2, 3]
        and scan[A, 2] == scan[A, 1] + 2
        and scan[ICT, 2] == scan[ICT, 1] + 2,
        "Order",
    )
    first = scan[A, 1] == 0
    labels = {
        k: targets_for(df, k[0])[0][0][:, 0 if k[0] == A else 2]
        for k, df in info.items()
    }
    z = {k: phases(rng, draws, 326) for k in KEYS}
    by_roi = []
    with np.load(folder / "regions.npz") as masks:
        for r, roi in enumerate(FOCAL):
            mask = masks[roi]
            noise = {}
            for k, y in labels.items():
                with np.load(folder / f"{k[0]}_{k[1]}_fit.npz") as fit:
                    w, e, *_ = fixed_gls(fit["x"], fit["y"][:, mask].astype(float))
                w = w[: len(y)]
                e = centered(e)
                power = np.mean(abs(fft.fft(e, axis=0)) ** 2, axis=1)
                scale = np.sqrt((abs(fft.fft(w)) ** 2 @ power).mean() / len(e) ** 2)
                # Commute the trial contrast with phase projection (prior to normalization).
                shifted = fft.irfft(fft.rfft(y @ w) * z[k].conj(), n=len(e))
                if idx == 0:
                    full = fft.irfft(fft.rfft(w) * z[k][0].conj(), n=len(e)) @ e
                    np.testing.assert_allclose(y @ full, shifted[0] @ e, atol=1e-9)
                noise[k] = (shifted @ e) / scale
            p = int(mask.sum())
            q = np.linalg.qr(centered(rng.normal(size=(4, p))).T)[0].T * np.sqrt(p)
            cases = []
            for mode, amp in CASES:
                seq = templates(q, mode if amp else "fixed")
                maps = {}
                for k, y in labels.items():
                    orient = -1 if r and k[0] == ICT else 1
                    x = orient * noise[k] + amp * np.sqrt(len(y)) * seq[scan[k]]
                    maps[k] = x / np.linalg.norm(x, axis=1, keepdims=True)
                same = sum((maps[t, 1] * maps[t, 2]).sum(1) for t in (A, ICT)) / 2
                cross = [(maps[A, i] * maps[ICT, j]).sum(1) for i, j in PAIRS]
                cases.append(np.stack(list(metrics(same, cross, first).values())))
            by_roi.append(cases)
    return first, np.mean(by_roi, axis=0)


def main(root, out, draws=2000):
    cohort = js(root / "groups.json")["screen19"]
    with ProcessPoolExecutor(10) as pool:
        runs = list(
            pool.map(
                person, [(i, root / "cache" / s, draws) for i, s in enumerate(cohort)]
            )
        )
    bridge = tsv(out / "bridge.tsv")
    results = []
    observed = {}
    for method, pre in (("ridge", ""), ("cosine", "cos_")):
        scores = pd.DataFrame(
            [
                metrics(
                    row[pre + "within"],
                    [row[f"{pre}cross{i}{j}"] for i, j in PAIRS],
                    first,
                )
                for (_, row), (first, _) in zip(bridge.iterrows(), runs, strict=True)
            ]
        )
        for k, y in scores.items():
            leave = (y.sum() - y) / (len(y) - 1)
            results.append(
                dict(
                    method=method,
                    metric=k,
                    median=y.median(),
                    trim=trim_mean(y, 0.2),
                    loo_min=leave.min(),
                    loo_max=leave.max(),
                    **interval(y),
                )
            )
        if method == "cosine":
            observed = scores.mean().to_dict()
    rows = []
    simulation = np.mean([m for first, m in runs], axis=0)
    for (mode, amp), group in zip(CASES, simulation, strict=True):
        for (k, value), x in zip(observed.items(), group, strict=True):
            rows.append(
                dict(
                    model=mode,
                    amplitude=amp,
                    metric=k,
                    observed=value,
                    mean=x.mean(),
                    q025=np.quantile(x, 0.025),
                    q975=np.quantile(x, 0.975),
                    draws=len(x),
                    below=(x <= value).sum(),
                    above=(x >= value).sum(),
                )
            )
    for name, records in [("timing", results), ("patterns", rows)]:
        pd.DataFrame(records).to_csv(
            out / f"export/{name}.tsv", sep="\t", index=False, mode="x"
        )
    print("Timing and projection checks passed")


if __name__ == "__main__":
    main(Path(os.environ["W"]), Path(os.environ["OUT"]))
