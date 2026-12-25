"""Letter only: independent reference, within-run time and response modulation."""

import numpy as np
import pandas as pd

from deck_data import RUNS, changes, inputs, publish, run_jobs
from deck_learning import trajectories, moderation
from feedback import check
from information_levels import add_frequency
from manuscript_stats import holm, interval
from searchlight import predict
from transfer import ICT, REGS, unit


def slope_weights(df, q):
    # Simultaneous task modulation columns per half; nuisance slopes held common.
    late = (df.trial.to_numpy() > 20).astype(float)
    p = (df.programmed.to_numpy() - 0.25) / 0.1
    x = np.column_stack([late, p * (1 - late), p * late])
    check(np.linalg.matrix_rank(q @ x) == 3, "Half-slope rank")
    weights = np.linalg.pinv(q @ x) @ q
    np.testing.assert_allclose(weights @ x, np.eye(3), atol=1e-8)
    return weights[1:]


def person(folder):
    frames, labs, images = inputs(folder, REGS)
    f, _ = trajectories(pd.concat([frames[ICT, j] for j in RUNS]), ICT)
    data = {}
    with np.load(folder / "regions.npz") as masks:
        raw = {j: np.load(folder / f"{ICT}_{j}_24.npy") for j in RUNS}
        for roi, x in images.items():
            offset = 0
            rows = []
            maps = []
            for j in RUNS:
                df = add_frequency(frames[ICT, j])
                prior = f[offset : offset + len(df)]
                offset += len(df)
                y, projs = labs[ICT, j]
                q = projs[0]
                train = x[ICT, 3 - j]
                test = x[ICT, j]
                pred = predict(
                    train, test, labs[ICT, 3 - j][0][:, :1], np.array([train.shape[-1]])
                )
                v = unit(q @ pred[0, :, 0])
                mean = raw[j][:, masks[roi]].mean(1)
                stats = moderation(df, prior, q, v)
                weights = slope_weights(df, q)
                maps.append(weights @ test[0])
                # Verify amplitude and lack of spillover into the other half.
                pattern = unit(np.arange(test.shape[-1]) - (test.shape[-1] - 1) / 2)
                effect = (
                    (df.trial.to_numpy() > 20) * (df.programmed.to_numpy() - 0.25) / 0.1
                )
                added = weights @ (test[0] + np.outer(effect, pattern))
                np.testing.assert_allclose(
                    added - maps[-1], np.stack([pattern * 0, pattern]), atol=1e-8
                )
                rows.append(
                    dict(
                        P=v @ y[:, 0],
                        fidelity=stats["base_fidelity"],
                        exposure=stats["base_exposure"],
                        P_mean=unit(q @ mean) @ y[:, 0],
                        forecast_mean=unit(q @ mean) @ y[:, 2],
                    )
                )
            table = pd.DataFrame(rows)
            table["recurring_product"] = (maps[0] * maps[1]).mean(1)
            table["recurring_cosine"] = [
                unit(a) @ unit(b) for a, b in zip(*maps, strict=True)
            ]
            data[roi] = table
    return data


def main():
    out, data = run_jobs(person)
    stats = []
    for roi in (*REGS, "VS_AH"):
        vals = np.stack(
            [
                (
                    item["ventral"] - item["anterior"] if roi == "VS_AH" else item[roi]
                ).values
                for item in data
            ]
        )
        for name, x in zip(
            data[0]["ventral"].columns, vals.transpose(2, 0, 1), strict=True
        ):
            meta = dict(roi=roi, metric=name)
            stats.extend(changes(x, meta))
            stats.append(dict(**meta, period="average", **interval(x.mean(1))))
    tab = pd.DataFrame(stats)
    select = ~tab.roi.isin(["V1V2", "VS_AH"])
    tab.loc[select, "holm4"] = (
        tab[select]
        .groupby(["metric", "period"])
        .p.transform(lambda x: holm(x.to_numpy()))
    )
    publish(out, "ict", tab)


if __name__ == "__main__":
    main()
