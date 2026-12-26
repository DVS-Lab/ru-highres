"""Control analyses for rank concordance, not independent trial-pair inference."""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from feedback import check
from learning_history import norm
from main_context import original
from manuscript_stats import tsv
from probability_history import histories, compare_ranks
from searchlight import predict
from study import infer, put
from transfer import A, ICT, centered, targets_for

REGIONS = {
    "VS": "ventral",
    "AH": "anterior",
    "DS": "dorsal",
    "PH": "posterior",
    "visual": "V1V2",
}
DRAWS = 2000


def rotate(d, rng):
    # Delivered outcomes only. Select independent offsets across ACT runs.
    n = len(d)
    shift = rng.integers(1, n, DRAWS)
    q = targets_for(d, A)[0][1][0]
    labels = norm(q @ d.points.to_numpy()[(np.arange(n)[:, None] - np.arange(n)) % n])
    return labels, np.r_[0, shift]


def counts(scores, rank_indices):
    i, j, p, q = rank_indices
    out = []
    for z in [p * q > 0, p * q < 0]:
        check(z.any(), "Missing agreement or conflict")
        a = np.sign(scores[i[z]] - scores[j[z]])
        out.append(np.r_[z.sum(), (a * q[z, None]).sum(0)])
    return np.stack(out)


def subject(job):
    folder, index = job
    rng = np.random.default_rng([261236, index])
    trials = histories(folder)
    labels = [rotate(tsv(folder / f"{A}_{i}.tsv"), rng) for i in (1, 2)]
    readouts = {}
    with np.load(folder / "regions.npz") as masks:
        for roi, region in REGIONS.items():
            mask = masks[region]

            def maps(t, j):
                return centered(
                    np.load(folder / f"{t}_{j}_24.npy", mmap_mode="r")[:, mask]
                )[None]

            train = [maps(A, i) for i in (1, 2)]
            for j, d in trials.items():
                proj = targets_for(d, ICT)[0][1][0]
                x = maps(ICT, j)
                predicted = []
                for a, (v, idx) in zip(train, labels, strict=True):
                    r = norm(proj @ predict(a, x, v, np.array([a.shape[-1]]))[0])
                    predicted.append(r[:, idx])
                readouts[roi, j] = np.stack(predicted)
    result = {}
    for j, d in trials.items():
        regional = readouts["VS", j] - readouts["AH", j]
        for key in ["Q", "E"]:
            ix = compare_ranks(d, key)
            result[key, "regional", j] = counts(regional.mean(0), ix)
            if key == "Q":
                for roi in REGIONS:
                    result[key, roi, j] = counts(readouts[roi, j].mean(0), ix)
                result[key, "no_final", j] = counts(
                    regional[0] if j == 2 else regional.mean(0), ix
                )
    return result


def summarize(values, ref):
    observed = values[:, 0]
    null = values[:, 1:].mean(0)
    chance = (
        1 + np.sum(abs(null - null.mean()) >= abs(observed.mean() - null.mean()))
    ) / (len(null) + 1)
    return dict(
        **infer(observed, ref),
        rotation=chance,
        null_mean=null.mean(),
        null_low=np.quantile(null, 0.025),
        null_high=np.quantile(null, 0.975),
    )


def main():
    w, _, first = original()
    o = Path(os.environ["O"])
    with ProcessPoolExecutor(5) as pool:
        inputs = list(
            pool.map(subject, [(w / "cache" / s, i) for i, s in enumerate(first.index)])
        )
    previous = tsv(o / "ranks.tsv")
    rows = []
    for key in ["Q", "E"]:
        grid = {}
        for roi in [*REGIONS, "regional", "no_final"] if key == "Q" else ["regional"]:
            z = np.stack([[v[key, roi, j] for j in [1, 2]] for v in inputs])
            for i, case in enumerate(["agree", "opposed"]):
                vals = z[:, :, i, :]
                if roi != "no_final" and roi in previous.roi.unique():
                    ref = previous[
                        (previous.roi == roi)
                        & (previous.target == key)
                        & (previous.case == case)
                    ]
                    for col, name in enumerate(["n", "total"]):
                        np.testing.assert_allclose(
                            vals[:, :, col],
                            ref.pivot(index="subject", columns="run", values=name).loc[
                                first.index
                            ],
                        )
                pooled = vals.sum(1)
                grid[roi, case] = 0.5 + 0.5 * pooled[:, 1:] / pooled[:, 0:1]
                if roi == "regional":
                    grid["equal_runs", case] = 0.5 + 0.5 * (
                        vals[:, :, 1:] / vals[:, :, :1]
                    ).mean(1)
        if key == "Q":
            for case in ["agree", "opposed"]:
                for region in ["VS", "AH"]:
                    grid[region + "_minus_visual", case] = (
                        grid[region, case] - grid["visual", case]
                    )
                grid["VS_minus_AH", case] = grid["VS", case] - grid["AH", case]
                for tag, g in [
                    ("ACT_first", first.values),
                    ("ICT_first", ~first.values),
                ]:
                    grid[tag, case] = grid["regional", case][g]
        for name in sorted({k for k, c in grid}):
            a, b = [grid[name, k] for k in ["agree", "opposed"]]
            for case, v in [("agree", a), ("opposed", b), ("difference", a - b)]:
                ref = 0 if "_minus_" in name or case == "difference" else 0.5
                rows.append(
                    dict(label=key, measure=name, case=case, **summarize(v, ref))
                )
    put("rank_checks", rows)
    print("All person/run pair counts and concordances match", len(first))


if __name__ == "__main__":
    main()
