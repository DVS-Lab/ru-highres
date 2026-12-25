"""Pre-draw deck learning, trial moderation, and out-of-person choice validation."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

from bonus_value import expected_gain
from bridge import FOCAL, paired
from deck_data import (
    DISTRIBUTION,
    RUNS,
    changes,
    inputs,
    publish,
    response,
    run_jobs,
    jackknife,
)
from evidence import bonus_accuracy
from feedback import TASKS, check
from information_levels import add_frequency
from manuscript_stats import interval, holm
from meaning import residual_cells
from searchlight import predict
from transfer import A, ICT, folds, unit


def trajectories(rows, task):
    counts = np.ones((3, 4), int)
    samples, fidelity, choices = [], [], []
    last = None
    for row in rows.itertuples():
        d = int(row.deck) - 1
        k = TASKS[task].index(str(row.outcome))
        prior = counts / counts.sum(1, keepdims=True)
        n = counts.sum(1) - 4
        check(
            n[d] == row.exposure and np.isclose(prior[d, k], row.p_prior),
            "Evidence history",
        )
        if task == ICT:
            fidelity.append(-np.sum((prior[d] - DISTRIBUTION[d]) ** 2))
        repeat = np.zeros(3)
        if last is not None and (last[0], last[1] + 1) == (row.run, row.trial):
            repeat[last[2]] = 1
        features = np.column_stack(
            [
                np.eye(3),
                repeat,
                n,
                np.log1p(n),
                1 / (4 + n),
                prior @ np.arange(1, 5) if task == A else np.zeros(3),
                -(prior * np.log2(prior)).sum(1),
                expected_gain(counts),
            ]
        )
        samples.append(features - features.mean(0))
        choices.append(d)
        counts[d, k] += 1
        last = row.run, row.trial, d
    return np.array(fidelity), (np.stack(samples), np.array(choices))


def moderation(frame, fidelity, q, y):
    p = frame.programmed.to_numpy() - 0.25
    time = frame.trial.to_numpy() / 40
    logn = np.log1p(frame.exposure.to_numpy())
    decks = pd.get_dummies(frame.deck, drop_first=True).to_numpy(float)
    fixed = np.column_stack(
        [p, time, time**2, logn, fidelity, decks, p[:, None] * decks]
    )
    result = {}
    for mode, proj in (("base", q), ("cell", residual_cells(q, frame))):
        for var, mod, other in (
            ("fidelity", fidelity, [time, time**2, logn]),
            ("exposure", logn, [time, time**2]),
            ("time", time, [logn]),
        ):
            z = proj @ np.column_stack([fixed, *[v * p for v in other]])
            # Drop numerically null singular directions (e.g. fixed cell means).
            r = proj - z @ np.linalg.pinv(z, rcond=1e-9)
            check(np.trace(r) > 3, "Insufficient moderator support")
            x = p * (mod - mod.mean())
            result[mode + "_" + var] = unit(r @ x) @ unit(r @ y)
            result[mode + "_" + var + "_fraction"] = np.sum((r @ x) ** 2) / np.sum(
                (x - x.mean()) ** 2
            )
    return result


def person(folder):
    frames, labs, images = inputs(folder, FOCAL)
    choices = {}
    for t in (A, ICT):
        both = pd.concat([frames[t, j] for j in RUNS], ignore_index=True)
        fidelity, choices[t] = trajectories(both, t)
    periods = []
    offset = 0
    transfer = [paired(folds(images[r], labs)[0]) for r in FOCAL]
    for j in RUNS:
        df = add_frequency(frames[ICT, j])
        f = fidelity[offset : offset + len(df)]
        offset += len(df)
        y, q = labs[ICT, j]
        forecast = df.p_prior.to_numpy()
        data = dict(
            fidelity=f.mean(),
            log_skill=np.log2(forecast / 0.25).mean(),
            deck_r=np.corrcoef(forecast, df.programmed)[0, 1],
            forecast_P=y[:, 0] @ y[:, 2],
            bonus=bonus_accuracy(both.iloc[:offset]),
        )
        out = response(images, labs, j)
        for name, v in out.items():
            data[name + "_P"] = v @ y[:, 0]
        for i in RUNS:
            trial = []
            for r in FOCAL:
                src = images[r][A, i]
                pred = predict(
                    src, images[r][ICT, j], labs[A, i][0], np.array([src.shape[-1]])
                )
                trial.append(unit(q[0] @ pred[0, :, 0]) @ y[:, 0])
            data[f"train{i}"] = trial[0] - trial[1]
        np.testing.assert_allclose(
            data["difference_P"], (data["train1"] + data["train2"]) / 2, atol=1e-8
        )
        cross = (transfer[0] - transfer[1])[:, j - 1].mean(0)
        for index, name in ((0, "P"), (1, "negative_U"), (2, "forecast"), (-2, "Z")):
            data["both_" + name] = cross[index]
        data["cos_P"] = sum(
            sign
            * np.mean(
                [
                    unit(labs[A, i][0][:, 0] @ images[r][A, i][0])
                    @ unit(y[:, 0] @ images[r][ICT, j][0])
                    for i in RUNS
                ]
            )
            for sign, r in zip((1, -1), FOCAL, strict=True)
        )
        data.update(moderation(df, f, q[0], out["difference"]))
        periods.append(data)
    return pd.DataFrame(periods), choices


def held_out(samples, excluded, widths):
    indices = [i for i in range(len(samples)) if i != excluded]
    x = np.concatenate([samples[i][0] for i in indices])
    y = np.concatenate([samples[i][1] for i in indices])
    ids = np.repeat(indices, [len(samples[i][1]) for i in indices])
    for i in indices:
        test = ids == i
        scale = x[~test].std(axis=(0, 1))
        features = x / np.where(scale > 1e-9, scale, 1)
        answers = y[~test]
        row = np.arange(len(answers))
        results = []
        for n in widths:
            train = features[~test, :, :n]

            def objective(b):
                lp = log_softmax(train @ b, axis=1)
                delta = np.exp(lp)
                delta[row, answers] -= 1
                return -lp[row, answers].sum() + b @ b / 2, np.einsum(
                    "ijk,ij->k", train, delta
                ) + b

            fit = minimize(
                objective,
                np.zeros(n),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 500, "ftol": 1e-11},
            )
            check(fit.success, "Choice fit failed")
            lp = log_softmax(features[test, :, :n] @ fit.x, axis=1)
            results.append((lp[np.arange(test.sum()), y[test]] / np.log(2), fit.x[-1]))
        yield i, results


def log_score(samples, excluded):
    scores = [
        [lp.mean() for lp, _ in fits]
        for _, fits in held_out(samples, excluded, (8, 9, 10))
    ]
    base, entropy, full = np.mean(scores, axis=0)
    return np.array([entropy - base, full - entropy, full - base])


def refit(args):
    samples, i = args
    return np.stack([log_score(samples[t], i) for t in (A, ICT)])


def main():
    out, results = run_jobs(person)
    samples = {t: [v[t] for _, v in results] for t in (A, ICT)}
    values = np.stack([d.values for d, v in results])
    rows = []
    for m, x in zip(results[0][0].columns, values.transpose(2, 0, 1), strict=True):
        if m.endswith("_fraction"):
            rows.append(
                dict(
                    metric=m,
                    period="descriptive",
                    mean=x.mean(),
                    low=x.min(),
                    high=x.max(),
                )
            )
        else:
            rows.extend(changes(x, dict(metric=m)))
            rows.append(dict(metric=m, period="average", **interval(x.mean(1))))
    primary = [
        r
        for r in rows
        if (r["metric"], r["period"])
        in [("difference_P", "change"), ("base_fidelity", "average")]
    ]
    check(len(primary) == 2, "Incomplete primary test")
    for r, p in zip(primary, holm([r["p"] for r in primary]), strict=True):
        r["holm2"] = p
    publish(out, "learning", rows)
    with ProcessPoolExecutor(6) as pool:
        fits = np.stack(
            list(pool.map(refit, [(samples, i) for i in range(-1, len(results))]))
        )
    choice = []
    for task, d in (
        ("ACT", fits[:, 0]),
        ("ICT", fits[:, 1]),
        ("difference", fits[:, 1] - fits[:, 0]),
    ):
        for k, key in enumerate(("entropy", "gain_given_entropy", "joint")):
            choice.append(dict(task=task, model=key, **jackknife(d[:, k])))
    publish(out, "deck_choice", choice)


if __name__ == "__main__":
    main()
