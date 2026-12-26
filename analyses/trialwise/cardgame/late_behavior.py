"""Order contrasts in response change and adjacent ACT choices."""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from feedback import check
from late_models import act_frame, difference, point_shape
from learning_order import association, attenuation, resample, standard
from learning_pairs import allocations
from main_context import original, read_scores
from manuscript_stats import tsv
from study import put, infer
from transfer import A, ICT
from held_choice import predict
from information_levels import add_frequency


def trends(d, signal, t):
    """Descriptive FILM outcome slopes, same covariate units in both runs."""
    v = d.points if t == A else d.programmed
    time = (d.trial.to_numpy() - 20.5) / 39
    repeated = np.log2(1 + d.groupby(["deck", "outcome"]).cumcount().to_numpy())
    cov = [
        np.ones(len(d)),
        d.rt,
        d.fd,
        d.exposure,
        np.log1p(d.exposure),
        pd.get_dummies(d.deck, drop_first=True).to_numpy(float),
    ]
    if t == ICT:
        cov.append(pd.get_dummies(d.outcome, drop_first=True).to_numpy(float))
    X = np.column_stack(cov)
    z = np.column_stack([time, repeated, (v - v.mean()) / (1 if t == A else 0.1)])
    residual = np.eye(len(d)) - X @ np.linalg.pinv(X, rcond=1e-9)
    # Linear time can alias cumulative exposure in a single-deck run.
    if np.linalg.matrix_rank(residual @ z, tol=1e-8) < 3:
        X = np.delete(X, [3, 4], axis=1)
        residual = np.eye(len(d)) - X @ np.linalg.pinv(X, rcond=1e-9)
        fallback = 1
    else:
        fallback = 0
    check(np.linalg.matrix_rank(residual @ z, tol=1e-8) == 3, "Trend alias")
    b = np.linalg.pinv(residual @ z) @ (residual @ signal)
    return dict(time=b[0], repeat=b[1], intensity=b[2], fallback=fallback)


def response(w, people):
    d = tsv(Path(os.environ["CARD"]) / "betas.tsv")
    d = d[(d.roi == "ventral") & d.subject.isin(people)]
    rows = []
    for s in people:
        f = w / "cache" / s
        mask = np.load(f / "regions.npz")["ventral"]
        for task, key in [(A, "ACT"), (ICT, "ICT")]:
            for j in [1, 2]:
                z = (
                    d[(d.subject == s) & (d.task == task) & (d.run == j)]
                    .set_index("term")
                    .value
                )
                path = f / f"{task}_{j}"
                ev = tsv(str(path) + ".tsv")
                if task == ICT:
                    ev = add_frequency(ev)
                signal = np.load(str(path) + "_24.npy", mmap_mode="r")[:, mask].mean(
                    axis=1
                )
                vals = trends(ev, signal, task)
                vals["mean"] = z["mean"]
                vals["film_mean"] = signal.mean()
                for k in ["points"] if task == A else ["P", "U", "S"]:
                    vals[k] = z[k + "_sd"]
                rows.extend(
                    dict(subject=s, task=key, run=j, term=k, value=v)
                    for k, v in vals.items()
                )
    return pd.DataFrame(rows)


def stay_data(f):
    d = f[f.stay_next.notna()]
    v = d.points.to_numpy()
    t = d.trial.to_numpy() / 40
    controls = np.column_stack(
        [t, t * t, d.exposure, d.rt, d.fd, d.prior, d.known, d.deck == 2, d.deck == 3]
    )
    x = np.column_stack([controls, v])
    grid = np.tile(x.mean(0), (2, 1))
    grid[:, -1] = [1, 4]
    slope = np.diff(predict(x, d.stay_next.to_numpy(), grid)).item() / 3
    shape = point_shape(f)
    # No reference to any neural score in the choice analysis.
    return dict(
        slope=slope,
        shape=np.corrcoef(shape, np.arange(4))[0, 1],
        stay=d.stay_next.mean(),
        RT=f.rt.mean(),
        points=v.mean(),
    ), d


def choice_models(d):
    v = d.points.to_numpy() - 2.5
    t = d.trial.to_numpy() / 40
    j = d.run.to_numpy() - 1
    g = d.ict_first.to_numpy(int)
    base = np.column_stack(
        [
            t,
            t * t,
            d.rt,
            d.fd,
            d.prior,
            d.known,
            d.exposure,
            d.deck == 2,
            d.deck == 3,
            g,
            j,
            j * g,
        ]
    )
    common = np.column_stack([base, v])
    return dict(
        base=base,
        points=common,
        signed_error=np.column_stack([base, d.rpe]),
        recent=np.column_stack([base, d.context]),
        unsigned=np.column_stack([base, abs(d.rpe)]),
        levels=np.column_stack([base, v == -0.5, v == 0.5, v == 1.5]),
        run_order=np.column_stack([common, v * j, v * g, v * g * j]),
    )


def choices(w, people, g):
    samples = []
    rows = []
    shapes = []
    for i, s in enumerate(people):
        curve = []
        for j in [1, 2]:
            f = act_frame(tsv(w / "cache" / s / f"{A}_{j}.tsv"))
            vals, d = stay_data(f)
            curve.append(point_shape(f))
            rows.extend(
                dict(subject=s, run=j, term=k, task="ACT", value=v)
                for k, v in vals.items()
            )
            samples.append(d.assign(subject=s, ict_first=g[i]))
        shapes.append(pearsonr(*curve).statistic)
    put("shape_agreement", [infer(shapes)])
    data = pd.concat(samples)
    x = choice_models(data)
    records = []
    for s in people:
        idx = (data.subject == s).to_numpy()
        y = data.stay_next.to_numpy()
        loss = {}
        for name, z in x.items():
            p = predict(z[~idx], y[~idx], z[idx])
            loss[name] = np.logaddexp(0, (1 - 2 * y[idx]) * p)
        for j in [0, 1, 2]:
            sel = np.ones(idx.sum(), bool) if j == 0 else data.run.to_numpy()[idx] == j
            records.append(
                dict(subject=s, run=j, **{k: v[sel].mean() for k, v in loss.items()})
            )
    errors = pd.DataFrame(records)
    put(
        "choice_prediction",
        [
            dict(
                run=j,
                ref=ref,
                model=k,
                loss=z[k].mean(),
                pairs=len(data) if j == 0 else (data.run == j).sum(),
                **infer(z[ref] - z[k]),
            )
            for j, z in errors.groupby("run")
            for ref in ["base", "points"]
            for k in x
            if k != ref
        ],
    )
    return pd.DataFrame(rows)


def summarize(frame, people, g, late, mode):
    o = Path(os.environ["O"])
    frame.to_csv(o / f"{mode}_people.tsv", sep="\t", mode="x", index=False)
    weights = allocations(g)
    perm = resample(g, 19999)
    boot = resample(g, 5000, True)
    rows = []
    links = []
    for (task, term), df in frame.groupby(["task", "term"]):
        x = (
            df.pivot(index="subject", columns="run", values="value")
            .loc[people, [1, 2]]
            .values
        )
        check(np.isfinite(x).all(), "Incomplete measure")
        if term == "fallback":
            print(task, "fallback runs", x.sum(), flush=True)
            continue
        a, b = x.T
        for period, val in [
            ("early", a),
            ("late", b),
            ("change", b - a),
            ("average", (a + b) / 2),
        ]:
            meta = dict(task=task, term=term, period=period)
            test = difference(val, g, weights)
            rows.append(
                dict(
                    **meta,
                    **infer(val),
                    ict_first=test["ict_first"],
                    act_first=test["act_first"],
                    gap=test["gap"],
                    gap_low=test["low"],
                    gap_high=test["high"],
                    order_p=test["order_p"],
                )
            )
            if period in ["change", "late"] and term not in [
                "shape",
                "stay",
                "points_mean",
            ]:
                stats = association(val, late, g, perm)
                mod = attenuation(late, g, standard(val), boot)
                links.append(
                    dict(**meta, **stats, **{"gap_" + k: v for k, v in mod.items()})
                )
    put(mode + "_change", rows)
    put(mode + "_links", links)


def main(mode):
    w, _, first = original()
    g = (~first).values
    q = read_scores(w, first)
    late = q[q.pair == 34].groupby("subject").VS.mean().loc[first.index].values
    if mode == "choices":
        frame = choices(w, first.index, g)
    elif mode == "response":
        frame = response(w, first.index)
    else:
        raise ValueError(mode)
    summarize(frame, first.index, g, late, mode)
    print(mode, "complete", len(first), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
