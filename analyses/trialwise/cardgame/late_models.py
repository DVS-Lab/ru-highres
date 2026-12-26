"""Exploratory re-scoring of prespecified feedback targets and physical pairs."""

import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from feedback import check
from held_choice import predict as logit
from information_levels import add_frequency
from learning_pairs import PAIRS, allocations
from learning_inputs import restart
from main_context import original, read_scores
from manuscript_stats import tsv
from observer_card import adjacent
from study import put
from transfer import A, ICT, KEYS, centered, targets_for, folds

REGIONS = {"VS": "ventral", "AH": "anterior"}


def clean(q, nuisance):
    """Project within the original nuisance-orthogonal subspace."""
    if not nuisance:
        return q
    x = q @ np.column_stack(nuisance)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    z = u[:, s > max(1e-9, s[0] * 1e-9)]
    return q - z @ z.T


def targets(q, columns):
    residual = q @ np.column_stack(columns)
    size = np.linalg.norm(residual, axis=0)
    check(min(size) > 1e-8 and np.trace(q) > 3, "Unidentified trial label")
    return residual / size, np.stack([q] * len(columns))


def act_frame(d):
    f = adjacent(d)
    np.testing.assert_allclose(f.stay_next, d.stay_next, equal_nan=True)
    # Previous observed points within this run; no future outcomes.
    f["past"] = f.points.expanding().mean().shift(1).fillna(2.5)
    f["context"] = f.points - f.past
    return f


def point_shape(f):
    """Estimate a choice-based log-odds shape, not a utility scale."""
    d = f.dropna(subset=["stay_next"])
    p = np.eye(4)[d.points.to_numpy(int) - 1]
    check((p.sum(0) > 0).all(), "No responses for one point level")
    t = d.trial.to_numpy() / 40
    x = np.column_stack(
        [t, t * t, d.exposure, d.rt, d.prior, d.known, d.deck == 2, d.deck == 3, p]
    )
    grid = np.tile(x.mean(0), (4, 1))
    grid[:, -4:] = np.eye(4)
    curve = logit(x, d.stay_next.to_numpy(), grid)
    return curve - curve.mean()


def training_shapes(w, people):
    data = {
        (s, j): act_frame(tsv(w / "cache" / s / f"{A}_{j}.tsv"))
        for s in people
        for j in (1, 2)
    }
    return {
        s: {
            j: dict(
                held=point_shape(pd.concat([data[k, j] for k in people if k != s])),
                alternate=point_shape(data[s, 3 - j]),
            )
            for j in (1, 2)
        }
        for s in people
    }


def variants(mode, events, base, shapes):
    yield "original", base
    opts = {}
    for key in KEYS:
        task, j = key
        y, p = base[key]
        q = p[0]
        d = events[key]

        def add(tag, v):
            opts.setdefault(tag, {})[key] = v

        if mode == "surprise":
            if task == ICT:
                a, u = y[:, :2].T
                s = d.surprise_bits.to_numpy()
                add("surprise", targets(q, [s]))
                add("surprise_unique", targets(clean(q, [a, u]), [s]))
                add("forecast", targets(q, [d.p_prior]))
                add("objective_surprise", targets(q, [-np.log2(d.programmed)]))
                add("reset_surprise", targets(q, [restart(d).surprise_bits]))
                add("remove_S", targets(clean(q, [s]), [a, u]))
                add("net", (y[:, 4:6], p[4:6]))
                add("strict", (y[:, 6:8], p[6:8]))
                add("unsigned_S", targets(q, [s]))
                add("unsigned_S_unique", targets(clean(q, [a, u]), [s]))
            else:
                for label in ["unsigned_S", "unsigned_S_unique"]:
                    add(label, targets(q, [abs(d.rpe)]))
        if mode == "habituation":
            time = d.trial.to_numpy() / 40 - 0.5
            repeat = d.groupby(["deck", "outcome"]).cumcount().to_numpy()
            raw = [d.points] if task == A else [d.programmed, d.shift_pp]
            trend = [(v - v.mean()) * time for v in raw]
            add("repeat", targets(clean(q, [np.log1p(repeat)]), raw))
            add("trend", targets(clean(q, trend), raw))
            add("repeat_trend", targets(clean(q, [np.log1p(repeat), *trend]), raw))
        if mode == "valuation" and task == A:
            v = d.points.to_numpy()
            labels = {
                "concave": np.log(v),
                "convex": v**2,
                "threshold": (v >= 3).astype(float),
                "signed_error": d.rpe,
                "unsigned_error": abs(d.rpe),
                "recent": d.context,
                "asymmetric": d.rpe.where(d.rpe >= 0, 2 * d.rpe),
                **{k: curve[v.astype(int) - 1] for k, curve in shapes[j].items()},
            }
            for name, value in labels.items():
                add(name, targets(q, [value]))
            add("points_given_expected", targets(clean(q, [d.expected]), [v]))
    for tag, overrides in opts.items():
        yield tag, base | overrides


def physical(first):
    # Folds: two directions with source run first in each direction.
    pairs = []
    for act_source in [True, False]:
        for i in [1, 2]:
            for j in [1, 2]:
                a, b = (i, j) if act_source else (j, i)
                s, t = sorted((2 * a - int(first), 2 * b - int(not first)))
                pairs.append(10 * s + t)
    check(sorted(pairs) == sorted(PAIRS * 2), "Physical run pairing")
    return np.array(pairs)


def score(x, labs):
    r = folds(x, labs)[0]
    if r.shape[1] == 1:
        return {"single": r[:, 0]}
    return {"T": r[:, 0] - r[:, 1], "P": r[:, 0], "U": r[:, 1]}


def worker(job):
    folder, first, mode, shapes = job
    frames = {}
    labs = {}
    maps = {r: {} for r in REGIONS}
    with np.load(folder / "regions.npz") as grid:
        for k in KEYS:
            t, j = k
            d = tsv(folder / f"{t}_{j}.tsv")
            frames[k] = act_frame(d) if t == A else add_frequency(d)
            labs[k] = targets_for(d, t)[0]
            x = np.load(folder / f"{t}_{j}_24.npy", mmap_mode="r")
            check(len(d) == len(x), "Trial alignment")
            for r, region in REGIONS.items():
                maps[r][k] = centered(x[:, grid[region]])[None]
    scores = []
    pairs = physical(first)

    def record(r, tag, x, labels):
        for metric, v in score(x, labels).items():
            for pair in PAIRS:
                a, b = v[pairs == pair]
                scores.append(
                    dict(
                        subject=folder.name,
                        roi=r,
                        spec=tag,
                        metric=metric,
                        pair=pair,
                        ACT=a,
                        ICT=b,
                        both=(a + b) / 2,
                    )
                )

    for tag, labels in variants(mode, frames, labs, shapes):
        for r, x in maps.items():
            record(r, tag, x, labels)
    if mode == "habituation":
        for r, x in maps.items():
            record(
                r,
                "unit_maps",
                {k: v / np.linalg.norm(v, axis=2, keepdims=True) for k, v in x.items()},
                labs,
            )
            record(
                r,
                "run_mean_removed",
                {k: v - v.mean(axis=1, keepdims=True) for k, v in x.items()},
                labs,
            )

            # Remove the feedback template's trial-varying amplitude as well.
            def project(v):
                u = v.mean(axis=1, keepdims=True)
                u = u / np.linalg.norm(u)
                return v - (v @ u.swapaxes(1, 2)) * u

            record(r, "template_removed", {k: project(v) for k, v in x.items()}, labs)
    return scores


def difference(x, g, weights):
    a, b = x[g], x[~g]
    test = ttest_ind(a, b, equal_var=False)
    ci = test.confidence_interval()
    delta = a.mean() - b.mean()
    return dict(
        n=len(g),
        ict_first=a.mean(),
        act_first=b.mean(),
        gap=delta,
        low=ci.low,
        high=ci.high,
        order_p=(abs(weights @ x) >= abs(delta) - 1e-12).mean(),
    )


def summarize(df, first, mode):
    g = (~first).values
    weights = allocations(g)

    def wide(f, direction):
        return (
            f.pivot(index="subject", columns="pair", values=direction)
            .loc[first.index, PAIRS]
            .values
        )

    rows = []
    delta = []
    for (roi, tag, metric), f in df.groupby(["roi", "spec", "metric"]):
        for source in ["both", "ACT", "ICT"]:
            x = wide(f, source)
            last = x[:, 2]
            others = x[:, [0, 1, 3]].mean(1)
            meta = dict(roi=roi, spec=tag, metric=metric, source=source)
            for label, v in [
                ("late", last),
                ("others", others),
                ("late_minus_others", last - others),
                ("all", x.mean(1)),
            ]:
                if source != "both" and label != "late":
                    continue
                rows.append(dict(**meta, which=label, **difference(v, g, weights)))
            if source == "both" and metric == "T" and tag != "original":
                refs = ["original"] + (["net"] if tag == "strict" else [])
                for ref in refs:
                    d = df[(df.roi == roi) & (df.metric == "T") & (df.spec == ref)]
                    z = wide(d, source) - x
                    for which, values in [("late", z[:, 2]), ("all", z.mean(1))]:
                        delta.append(
                            dict(
                                **meta,
                                which=which,
                                ref=ref,
                                **difference(values, g, weights),
                            )
                        )
    put(mode + "_pairs", rows)
    put(mode + "_reductions", delta)


def main(mode):
    w, _, first = original()
    shapes = training_shapes(w, first.index) if mode == "valuation" else {}
    jobs = [(w / "cache" / s, bool(first[s]), mode, shapes.get(s)) for s in first.index]
    with ProcessPoolExecutor(5) as pool:
        df = pd.DataFrame(sum(pool.map(worker, jobs), []))
    q = read_scores(w, first)
    for roi in REGIONS:
        for metric, col in [("T", roi), ("P", roi + "_P"), ("U", roi + "_U")]:
            d = df[(df.spec == "original") & (df.roi == roi) & (df.metric == metric)]
            a = d.set_index(["subject", "pair"]).sort_index()
            b = q.pivot(
                index=["subject", "pair"], columns="source", values=col
            ).sort_index()
            np.testing.assert_allclose(a[["ACT", "ICT"]], b[["ACT", "ICT"]], atol=1e-8)
    if mode == "surprise":
        prev = tsv(Path(os.environ["PREV"]) / "export/pair_checks.tsv")
        for tag in ["strict", "net", "original"]:
            s = df[(df.spec == tag) & (df.metric == "T") & (df.roi == "VS")]
            x = s.pivot(index="subject", columns="pair", values="both").loc[
                first.index, PAIRS
            ]
            np.testing.assert_allclose(
                x[~first].mean() - x[first].mean(),
                prev[prev.spec == tag].set_index("pair").loc[PAIRS, "delta"],
                atol=1e-8,
            )
    df.to_csv(
        Path(os.environ["O"]) / (mode + "_folds.tsv"), index=False, sep="\t", mode="x"
    )
    summarize(df, first, mode)
    print(mode, "validated", len(first), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
