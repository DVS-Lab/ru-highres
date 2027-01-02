"""Bounded simulated cohorts with finite schedules, observed misses and injected retention."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from learning import RET, sequence, logfit, forecast, quiz
from choice_models import dataset
from cohorts import groups
from summaries import save


def cohort(job):
    rep, model, run, t, who, base, alt = job
    rng = np.random.default_rng([3823, rep, model])
    # M2 .85 is the largest departure from a fixed observer on this grid.
    truth = [
        np.full(19, 2),
        np.full(19, 2),
        np.zeros(19, int),
        rng.integers(3, size=19),
    ][model]
    x, y, cue = [], [], []
    for j in range(19):
        mask = who == j
        a, b, _, _, c = sequence(
            run[mask],
            t[mask],
            True,
            rng=rng,
            coef=(base if model == 0 else alt)[None],
            mode=truth[j : j + 1] if model else None,
            nodes=20,
        )
        x.append(a[0])
        y.append(b[0])
        cue.append(quiz(c[0], nodes=20)[0][..., 0] * 50)
    a, b, v = map(np.concatenate, (x, y, cue))
    log = []
    selected = []
    means = []
    recovered = []
    for j in range(19):
        test = who == j
        p, q, k, w = forecast(a, v, b, who, ~test, test)
        log.append(np.log(p[np.arange(test.sum()), :, b[test]]).mean(0))
        selected.append(k == truth[j])
        means.append(q[-1] @ RET)
        recovered.append(w)
    scores = np.mean(log, 0)
    return dict(
        model=model,
        rep=rep,
        best=scores.argmax(),
        pooled=np.mean(selected),
        mae=np.mean(abs(RET[truth] - means)),
        weight=np.mean(recovered),
        truth_weight=alt[-1] if model else 0,
        gain=scores[3] - scores[0],
        adaptive=scores[3] - scores[2],
        r=np.corrcoef(means, RET[truth])[0, 1] if model == 3 else np.nan,
    )


if __name__ == "__main__":
    x, y, _, _, run, t, who, v = dataset(groups()["main"])
    base = logfit(x, y)
    alt = logfit(np.concatenate([x, 50 * v[:, 0, :, :1]], axis=2), y)
    with ProcessPoolExecutor(8) as pool:
        d = pd.DataFrame(
            pool.map(
                cohort,
                [(i, m, run, t, who, base, alt) for i in range(12) for m in range(4)],
            )
        )
    save(
        "recovery",
        [
            dict(
                model=m,
                reps=len(z),
                **{f"wins{j}": sum(z.best == j) for j in range(4)},
                **z.drop(columns=["model", "best", "rep"]).mean().to_dict(),
            )
            for m, z in d.groupby("model")
        ],
    )
