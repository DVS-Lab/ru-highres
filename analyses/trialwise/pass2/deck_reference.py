"""Separate predictive direction from time using a constant cross-game reference."""

import numpy as np
import pandas as pd

from deck_data import RUNS, changes, inputs, publish, run_jobs
from manuscript_stats import tsv, holm
from meaning import readout
from searchlight import predict
from transfer import ICT, REGS, unit


def person(folder):
    frames, labs, images = inputs(folder, REGS)
    records = {}
    for roi, x in images.items():
        raw = [x[ICT, j][0] for j in RUNS]
        scale = np.sqrt(sum(a.var(axis=0) for a in raw) / 2)
        scale[scale < 1e-10] = 1
        xs = [(v - v.mean(0)) / scale for v in raw]
        gram = [a @ a.T for a in xs]
        shared = []
        for j in RUNS:
            v, w = j - 1, 2 - j
            y, q = labs[ICT, j]
            target = y[:, 0]
            src = labs[ICT, 3 - j][0][:, 0]
            act = readout(x, labs, j) @ target
            pred = predict(
                raw[w][None], raw[v][None], src[:, None], np.array([len(scale)])
            )
            original = unit(q[0] @ pred[0, :, 0]) @ target
            fixed = xs[w].T @ src
            adaptive = xs[w].T @ np.linalg.solve(
                gram[w] + np.eye(len(src)) * len(scale), src
            )
            signal = q[0] @ (xs[v] @ fixed)
            shared.append(
                dict(
                    original=original,
                    ACT=act,
                    common_scale=target @ unit(q[0] @ (xs[v] @ adaptive)),
                    matched_filter=target @ unit(signal),
                    numerator=target @ signal / len(scale),
                    denominator=np.linalg.norm(signal) / len(scale),
                )
            )
        np.testing.assert_allclose(
            shared[0]["numerator"], shared[1]["numerator"], atol=1e-8
        )
        records[roi] = pd.DataFrame(shared)
    return records


def main():
    out, data = run_jobs(person)
    rows = []
    for roi in REGS:
        vals = np.stack([d[roi].values for d in data])
        for key, x in zip(data[0][roi].columns, vals.transpose(2, 0, 1), strict=True):
            if key != "numerator":
                rows.extend(changes(x, dict(roi=roi, metric=key)))
    tab = pd.DataFrame(rows)
    prior = tsv(out / "export/ict.tsv").query(
        "metric=='P' and period=='change' and roi!='VS_AH'"
    )
    np.testing.assert_allclose(
        tab.query("metric=='original' and period=='change'")["mean"], prior["mean"]
    )
    sel = tab.roi != "V1V2"
    tab.loc[sel, "holm4"] = (
        tab[sel].groupby(["metric", "period"]).p.transform(lambda p: holm(p.to_numpy()))
    )
    publish(out, "reference", tab)


if __name__ == "__main__":
    main()
