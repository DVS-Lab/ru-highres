"""Direct timing contrasts for neural, sensory and nuisance dimensions."""

from pathlib import Path
import os
import numpy as np
import pandas as pd

from bridge import PAIRS, paired
from continuous import controls
from deck_data import inputs, publish, run_jobs
from feedback import check
from manuscript_stats import interval, holm, tsv
from stationarity import metrics
from transfer import A, ICT, KEYS, REGS, folds, unit


def nuisance(df, task, name):
    c = controls(df, "points" if task == A else "programmed", "feedback", True)
    if task == ICT:
        c = np.column_stack([c, np.log1p(df.exposure)])
    # Keep the nuisance of interest; otherwise regress the original covariates.
    # Five fixed columns, then one indicator per observed nonreference deck.
    fd = 5 + df.deck.nunique() - 1
    # Exposure can be exactly linear in trial order. Time is a broad drift control.
    time_columns = [1, 2, 4] + ([c.shape[1] - 1] if task == ICT else [])
    omit = {"time": time_columns, "rt": [3], "fd": [fd]}[name]
    check(np.allclose(c[:, fd], df.fd), "Unexpected design")
    a = np.delete(c, omit, axis=1)
    q = np.eye(len(df)) - a @ np.linalg.pinv(a, rcond=1e-10)
    v = df["trial" if name == "time" else name].to_numpy()
    return unit(q @ v)[:, None], q[None]


def comparisons(labs, frames):
    grid = {s: {} for s in ("axis", "unsigned", "orthogonal", "rt", "time", "fd")}
    for k in KEYS:
        v, q = labs[k]
        t = k[0]
        y = v[:, 0] if t == A else v[:, -2]
        grid["axis"][k] = y[:, None], q[:1]
        unsigned = unit(q[0] @ abs(frames[k].rpe.to_numpy())) if t == A else y
        grid["unsigned"][k] = unsigned[:, None], q[:1]
        grid["orthogonal"][k] = (y if t == A else v[:, -1])[:, None], q[:1]
        for name in ("rt", "time", "fd"):
            grid[name][k] = nuisance(frames[k], t, name)
    return grid


def spatial(x, labs=None):
    slope = {
        k: unit((labs[k][0][:, 0] @ x[k][0]) if labs else x[k][0].mean(0)) for k in KEYS
    }
    return np.array([slope[A, i] @ slope[ICT, j] for i, j in PAIRS])


def person(folder):
    frames, labs, images = inputs(folder, REGS)
    grid = comparisons(labs, frames)
    first = int(frames[A, 1].scan.iloc[0]) == 1
    records = []
    for r, x in images.items():
        for name, d in grid.items():
            for method, pairs in (
                ("ridge", paired(folds(x, d)[0])[:, :, 0].ravel()),
                ("cosine", spatial(x, d)),
            ):
                records.append(
                    dict(roi=r, target=name, method=method, **metrics(0, pairs, first))
                )
        records.append(
            dict(roi=r, target="mean", method="cosine", **metrics(0, spatial(x), first))
        )
    return first, pd.DataFrame(records).drop(columns=["within", "gap"])


def main():
    out, results = run_jobs(person)
    first = np.array([f for f, frame in results])
    data = pd.concat([frame.assign(person=i) for i, (_, frame) in enumerate(results)])
    previous = tsv(Path(os.environ["PREV"]) / "export/timing.tsv")
    rows, tests = [], []
    for method, frame in data.groupby("method"):
        for key in (
            "same",
            "opposing",
            "midpoint",
            "distant",
            "shift",
            "matched_lag",
            "cross",
        ):
            wide = frame.pivot(index="person", columns=["target", "roi"], values=key)
            focal = (
                wide.xs("ventral", level=1, axis=1)
                - wide.xs("anterior", level=1, axis=1)
            ) / 2
            other = (
                wide.xs("dorsal", level=1, axis=1)
                - wide.xs("posterior", level=1, axis=1)
            ) / 2
            anchor = previous[(previous.method == method) & (previous.metric == key)]
            check(len(anchor) == 1, "Previous diagnostic missing")
            np.testing.assert_allclose(
                focal["axis"].mean(), anchor["mean"].item(), atol=1e-7
            )
            for name, values in (("VS_AH", focal), ("DS_PH", other)):
                for target, v in values.items():
                    rows.append(
                        dict(
                            method=method,
                            roi=name,
                            metric=key,
                            target=target,
                            **interval(v),
                        )
                    )
            for (target, r), v in wide.items():
                rows.append(
                    dict(method=method, roi=r, metric=key, target=target, **interval(v))
                )
            if key not in ("shift", "matched_lag"):
                continue
            axis = wide["axis"]
            differences = dict(
                regional=focal["axis"] - other["axis"],
                VS_visual=axis.ventral - axis.V1V2,
                AH_visual=axis.V1V2 - axis.anterior,
                order=None,
                **{n: focal["axis"] - v for n, v in focal.items() if n != "axis"},
            )
            for name, v in differences.items():
                if name == "order":
                    for label, mask in (("ACT_first", first), ("ICT_first", ~first)):
                        rows.append(
                            dict(
                                method=method,
                                roi=label,
                                metric=key,
                                target="axis",
                                **interval(focal["axis"][mask]),
                            )
                        )
                    continue
                tests.append(
                    dict(method=method, metric=key, contrast=name, **interval(v))
                )
    df = pd.DataFrame(tests)
    df["holm"] = df.groupby(["method", "metric"]).p.transform(
        lambda p: holm(p.to_numpy())
    )
    publish(out, "specificity", rows)
    publish(out, "timing_pairs", df)


if __name__ == "__main__":
    main()
