"""Challenge expected information value with history controls and resetting beliefs."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from bonus_value import expected_gain
from deck_data import jackknife, publish, run_jobs
from deck_learning import trajectories, held_out
from feedback import TASKS
from manuscript_stats import tsv, interval
from transfer import A, ICT


def histories(rows, task):
    ongoing = np.ones((3, 4), int)
    extra, reset = [], []
    run = None
    for row in rows.itertuples():
        if row.run != run:
            run = row.run
            counts = np.ones((3, 4), int)
            past = {}
            last = np.zeros(3)
        j = int(row.deck) - 1
        t = row.trial
        n = ongoing.sum(1) - 4
        p = ongoing / ongoing.sum(axis=1, keepdims=True)
        ordinal = p @ np.arange(1, 5) if task == ICT else np.zeros(3)
        features = np.column_stack(
            [
                *[past.get(t - lag, np.zeros(3)) for lag in range(2, 6)],
                counts.sum(1) - 4,
                np.log1p(t - last),
                n == n.min(),
                last == 0,
                np.eye(11)[np.minimum(n, 10)],
                ordinal,
            ]
        )
        extra.append(features - features.mean(0))
        reset.append(expected_gain(counts))
        k = TASKS[task].index(str(row.outcome))
        counts[j, k] += 1
        ongoing[j, k] += 1
        past[t] = np.eye(3)[j]
        last[j] = t
    reset = np.stack(reset)
    return np.stack(extra), reset - reset.mean(1, keepdims=True)


def person(folder):
    items = {}
    for t in (A, ICT):
        rows = pd.concat([tsv(folder / f"{t}_{j}.tsv") for j in (1, 2)])
        _, (x, y) = trajectories(rows, t)
        h, reset = histories(rows, t)
        early = rows.run.to_numpy() == 1
        np.testing.assert_allclose(x[early, :, -1], reset[early], atol=1e-9)
        rich = np.concatenate([x[:, :, :-1], h, x[:, :, -1:]], axis=2)
        both = np.concatenate(
            [rich[:, :, :-1], reset[:, :, None], rich[:, :, -1:]], axis=2
        )
        items[t] = dict(
            simple=(x, y),
            rich=(rich, y),
            carry=(both, y),
            early=early,
            preference=x[np.arange(len(y)), y, -1] * 1.5,
        )
    return items


def fit(job):
    data, task, spec, excluded = job
    samples = [v[task][spec] for v in data]
    k = samples[0][0].shape[2]
    gains = []
    slopes = []
    for i, results in held_out(samples, excluded, (k - 1, k)):
        (base, _), (full, coef) = results
        d = full - base
        early = data[i][task]["early"]
        gains.append([d.mean(), d[early].mean(), d[~early].mean()])
        slopes.append(coef)
    return task, spec, excluded, np.mean(gains, axis=0), np.array(slopes)


def main():
    out, data = run_jobs(person)
    jobs = [
        (data, t, s, i)
        for t in (A, ICT)
        for s in ("simple", "rich", "carry")
        for i in range(-1, len(data))
    ]
    scores = {}
    signs = []
    with ProcessPoolExecutor(6) as pool:
        for t, s, i, gains, coefs in pool.map(fit, jobs, chunksize=3):
            scores[t, s, i] = gains
            if i == -1:
                signs.append(
                    dict(
                        task=t,
                        spec=s,
                        mean=coefs.mean(),
                        low=coefs.min(),
                        high=coefs.max(),
                        positive=(coefs > 0).sum(),
                    )
                )
    rows, preference = [], []
    prev = tsv(out / "export/deck_choice.tsv").query("model=='gain_given_entropy'")
    for spec in ("simple", "rich", "carry"):
        a, b = [
            np.stack([scores[t, spec, i] for i in range(-1, len(data))])
            for t in (A, ICT)
        ]
        for task, row in (("ACT", a), ("ICT", b), ("difference", b - a)):
            if spec == "simple":
                np.testing.assert_allclose(
                    row[0, 0], prev[prev.task == task]["mean"].item(), atol=1e-8
                )
            for key, v in zip(
                ("overall", "early", "late", "change"),
                [*row.T, row[:, 2] - row[:, 1]],
                strict=True,
            ):
                rows.append(dict(task=task, spec=spec, period=key, **jackknife(v)))
    for period in ("early", "late", "overall"):

        def obs(x):
            mask = x["early"]
            y = x["preference"]
            if period == "overall":
                return y.mean()
            return y[mask if period == "early" else ~mask].mean()

        a, b = [np.array([obs(v[t]) for v in data]) for t in (A, ICT)]
        for task, val in (("ACT", a), ("ICT", b), ("difference", b - a)):
            preference.append(dict(task=task, period=period, **interval(val)))
    publish(out, "strategy", rows)
    publish(out, "preference", preference)
    publish(out, "signs", signs)


if __name__ == "__main__":
    main()
