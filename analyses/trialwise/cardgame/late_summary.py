"""Paired regional estimates and transparent cross-checks for response change."""

from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from feedback import check
from information_levels import add_frequency
from late_models import difference
from learning_order import attenuation, resample, standard
from learning_pairs import allocations
from main_context import original, read_scores
from manuscript_stats import tsv
from study import A, ICT, put, infer
from transfer import KEYS


def regional(o, people, g, weights):
    rows = []
    for mode in ["surprise", "habituation", "valuation"]:
        d = tsv(o / f"{mode}_folds.tsv")
        for (name, m), v in d.groupby(["spec", "metric"]):
            if m not in ["T", "single"]:
                continue
            if name == "original" and mode != "surprise":
                continue

            def get(roi):
                return (
                    v[v.roi == roi]
                    .pivot(index="subject", columns="pair", values="both")
                    .loc[people, [12, 23, 34, 14]]
                    .values
                )

            vs, ah = get("VS"), get("AH")
            for roi, x in [("VS", vs), ("AH", ah), ("VS_minus_AH", vs - ah)]:
                late = x[:, 2]
                other = x[:, [0, 1, 3]].mean(1)
                for label, y in [
                    ("late", late),
                    ("others", other),
                    ("all", x.mean(1)),
                    ("late_minus_others", late - other),
                ]:
                    z = difference(y, g, weights)
                    rows.append(
                        dict(
                            domain=mode,
                            spec=name,
                            metric=m,
                            roi=roi,
                            which=label,
                            **infer(y),
                            order_gap=z["gap"],
                            order_p=z["order_p"],
                        )
                    )
    put("population", rows)


def simple_slopes(folder):
    # Avoid treating near-collinear exposure and time as separate effects.
    mask = np.load(folder / "regions.npz")["ventral"]
    rows = []
    for t, j in KEYS:
        d = tsv(folder / f"{t}_{j}.tsv")
        y = np.load(folder / f"{t}_{j}_24.npy", mmap_mode="r")[:, mask].mean(axis=1)
        p = d.points if t == A else add_frequency(d).programmed
        trial = (d.trial.to_numpy() - 20.5) / 39
        repeat = np.log2(1 + d.groupby(["deck", "outcome"]).cumcount().values)
        control = [
            np.ones(len(y)),
            d.rt,
            d.fd,
            p,
            pd.get_dummies(d.deck, drop_first=True).to_numpy(float),
        ]
        if t == ICT:
            control.append(pd.get_dummies(d.outcome, drop_first=True).to_numpy(float))
        x = np.column_stack(control)
        q = np.eye(len(y)) - x @ np.linalg.pinv(x)
        r = q @ np.column_stack([trial, repeat])
        check(np.linalg.matrix_rank(r, tol=1e-8) == 2, "Unsupported trend")
        joint = np.linalg.pinv(r) @ y
        rows.append(
            dict(
                task="ACT" if t == A else "ICT",
                run=j,
                subject=folder.name,
                time=joint[0],
                repeat=joint[1],
                marginal_time=r[:, 0] @ y / (r[:, 0] @ r[:, 0]),
            )
        )
    return rows


def main():
    w, _, first = original()
    o = Path(os.environ["O"])
    g = (~first).values
    weights = allocations(g)
    people = first.index
    regional(o, people, g, weights)
    with ProcessPoolExecutor(5) as pool:
        m = pd.DataFrame(
            sum(pool.map(simple_slopes, [w / "cache" / s for s in people]), [])
        )
    raw = tsv(o / "response_people.tsv")
    ev = (
        raw[raw.term == "mean"]
        .pivot(index="subject", columns=["task", "run"], values="value")
        .loc[people]
    )

    def change(task):
        return (ev[task, 2] - ev[task, 1]).values

    measures = {"ICT_minus_ACT_change": change("ICT") - change("ACT")}
    for task, f in m.groupby("task"):
        for key in ["time", "repeat", "marginal_time"]:
            measures[task + "_" + key] = (
                f.groupby("subject")[key].mean().loc[people].values
            )
    rows = []
    for name, v in measures.items():
        z = difference(v, g, weights)
        rows.append(
            dict(measure=name, **infer(v), order_gap=z["gap"], order_p=z["order_p"])
        )
    put("response_checks", rows)
    q = read_scores(w, first)
    late = q[q.pair == 34].groupby("subject").VS.mean().loc[people].values
    c = tsv(o / "choices_people.tsv")
    s = (
        c[c.term == "slope"]
        .pivot(index="subject", columns="run", values="value")
        .loc[people]
    )
    joint = np.column_stack([change("ACT"), change("ICT"), s[2] - s[1]])
    idx = resample(g, 10000, True)
    rows = []
    for key, x in [("means", joint[:, :2]), ("means_and_slope", joint)]:
        rows.append(dict(model=key, **attenuation(late, g, standard(x), idx)))
    put("joint", rows)
    print("Regional scores and trends verified", len(people))


if __name__ == "__main__":
    main()
