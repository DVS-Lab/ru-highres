"""Compare endogenous exposure, fixed and discounted bonus uncertainty, held out by person."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.special import softmax
from deck_replay import gain
from study import roots, A, ICT
from cohorts import groups, frame
from learning import deficit, sequence, logfit, forecast, quiz, feedback, RET
from summaries import estimate, save

TASKS = ["ACT", "ICT"]


def sample(s, info):
    f = roots()[1] / "cache" / s
    d = pd.concat([frame(f, ICT if info else A, r) for r in (1, 2)], ignore_index=True)
    y = d.deck.to_numpy(int) - 1
    z = (
        np.array(["DKXZ".index(v) for v in d.outcome])
        if info
        else d.points.to_numpy(int) - 1
    )
    run = d.run.to_numpy(int) - 1
    t = d.trial.to_numpy(int)
    x, _, _, n, c = sequence(run, t, info, y, z)
    x, n, c = x[0], n[0], c[0]
    np.testing.assert_array_equal(n[np.arange(len(y)), y], d.exposure)
    np.testing.assert_allclose(feedback(c[:, 2], y, z)[0], d.p_prior)
    return x, y, z, n, c, run, t, d


def fit_person(job):
    index, s, info = job
    x, y, z, n, c, run, t, d = sample(s, info)
    k = TASKS[info]
    b = logfit(x, y)
    raw = deficit(n)
    ok = n.min(1) > 0
    central = abs(raw).max(1) <= 10
    co = dict(
        all=b[-1],
        visited=logfit(x[ok], y[ok])[-1],
        trim=logfit(x[central], y[central])[-1],
        nonlinear=logfit(np.concatenate([x, abs(x[..., -1:])], 2), y)[-1],
        habitless=logfit(x[:, :, [0, 1, -1]], y)[-1],
        first=logfit(x[run == 0], y[run == 0])[-1],
        last=logfit(x[run == 1], y[run == 1])[-1],
    )
    # Retain relative deficits of the other two decks, recenter the set after perturbation.
    hist = []
    for step in range(-8, 9):
        new = x.copy()
        pred = []
        for j in range(3):
            delta = step / 5 - x[:, j, -1]
            new[:, :, -1] = x[:, :, -1] - delta[:, None] / 2
            new[:, j, -1] = step / 5
            pred.append(softmax(new @ b, axis=1)[:, j])
        support = abs(raw - step) < 0.5
        hist.append(
            dict(
                task=k,
                step=step,
                prob=np.mean(pred),
                options=support.sum(),
                hits=support[np.arange(len(y)), y].sum(),
            )
        )
    rng = np.random.default_rng([2117, index, info])
    null = logfit(x[:, :, :-1], y)
    sim = sequence(run, t, info, rng=rng, coef=np.tile(null, (200, 1)))
    co["null"] = np.array([logfit(a, v)[-1] for a, v in zip(*sim[:2])])
    spread = raw.std(1)
    diag = dict(
        choices=len(y),
        visited=ok.sum(),
        trim=central.sum(),
        r_time=np.corrcoef(np.arange(len(y)), spread)[0, 1],
        max_imbalance=abs(raw).max(),
        late_spread=spread[run == 1].mean(),
        early_spread=spread[run == 0].mean(),
        r_exposure=np.corrcoef(n.ravel(), raw.ravel())[0, 1],
        rt=d.rt.mean(),
        order=int(d.scan.iloc[0] == 1),
    )
    np.savez(
        Path(os.environ["O"]) / f"{index}_{k}_history.npz",
        task=k,
        run=run + 1,
        trial=t,
        exposures=n,
        deficit=raw,
        deck=y + 1,
        p=c[:, 2] / c[:, 2].sum(-1, keepdims=True),
        observed=z,
        probability=d.p_prior,
        update=d.update_bits,
    )
    return co, hist, diag


def exploration(pool, ids):
    slopes = []
    curves = []
    checks = []
    for i, k in enumerate(TASKS):
        a, b, d = zip(*pool.map(fit_person, [(j, s, i) for j, s in enumerate(ids)]))
        slopes.append({z: np.stack([r[z] for r in a]) for z in a[0]})
        curves.extend(sum(b, []))
        for name, v in pd.DataFrame(d).items():
            checks.append(
                dict(
                    task=k,
                    term=name,
                    mean=v.mean(),
                    minimum=v.min(),
                    maximum=v.max(),
                    total=v.sum(),
                )
            )
    save("choice_inventory", checks)
    data = pd.DataFrame(curves)
    save(
        "curve_difference",
        [
            dict(
                step=step,
                **estimate(
                    g[g.task == "ICT"].prob.to_numpy()
                    - g[g.task == "ACT"].prob.to_numpy()
                ),
            )
            for step, g in data.groupby("step")
        ],
    )
    save(
        "curves",
        [
            dict(
                task=k,
                step=j,
                n=len(v),
                options=v.options.sum(),
                people=(v.options > 0).sum(),
                observed=v.hits.sum() / v.options.sum() if v.options.sum() else np.nan,
                predicted=v.prob.mean(),
                sem=v.prob.sem(),
            )
            for (k, j), v in data.groupby(["task", "step"])
        ],
    )
    rows = []
    for j, k in enumerate([*TASKS, "ICT-ACT"]):

        def values(name, j=j):
            return slopes[j][name] if j < 2 else slopes[1][name] - slopes[0][name]

        for name in slopes[0]:
            if name != "null":
                rows.append(
                    dict(task=k, model=name, **estimate(values(name), flip=True))
                )
        nul = values("null").mean(0)
        obs = values("all").mean()
        rows.append(
            dict(
                task=k,
                model="habit_replay",
                n=len(nul),
                mean=nul.mean(),
                low=np.quantile(nul, 0.025),
                high=np.quantile(nul, 0.975),
                p=(1 + (abs(nul - nul.mean()) >= abs(obs - nul.mean())).sum())
                / (1 + len(nul)),
            )
        )
    save("exploration", rows)


def dataset(ids):
    data = [sample(s, 1) for s in ids]
    x, y, z, n, c, run, t = [np.concatenate(v) for v in list(zip(*data))[:7]]
    who = np.repeat(np.arange(len(ids)), [len(a[0]) for a in data])
    benefit = np.concatenate([quiz(v)[0] for v in np.array_split(c, 20)])
    for j in range(2):
        np.testing.assert_allclose(
            benefit[:, 2, :, j], gain(c[:, 2].astype(int), uncertainty=not j), atol=1e-8
        )
    return x, y, z, c, run, t, who, benefit


def validation(ids):
    x, y, z, c, run, t, who, v = dataset(ids)
    cue = v[..., 0] * 50
    rows = []
    diagnostics = []
    param = []
    bins = []
    for i in range(len(ids)):
        test = who == i
        pred, post, k, b = forecast(x, cue, y, who, ~test, test)
        ix = np.arange(test.sum())
        lp = np.log(pred[ix, :, y[test]])
        for r in (0, 1, 2):
            mask = run[test] == r if r != 2 else ix >= 0
            sr = lp[mask].mean(0)
            vals = {f"M{j}": a for j, a in enumerate(sr)}
            rows.append(
                dict(
                    run=r + 1,
                    **vals,
                    **{
                        f"M{j}-M{h}": sr[j] - sr[h]
                        for j in range(1, 4)
                        for h in range(j)
                    },
                )
            )
            for j in range(4):
                p = pred[mask, j]
                truth = y[test][mask]
                diagnostics.append(
                    dict(
                        run=r + 1,
                        model=j,
                        accuracy=np.mean(p.argmax(1) == truth),
                        confidence=p.max(1).mean(),
                        brier=np.mean(((p - np.eye(3)[truth]) ** 2).sum(1)),
                        repeat=np.mean(
                            p[np.arange(len(p)), x[test][mask, :, 2].argmax(1)]
                            * x[test][mask, :, 2].sum(1)
                        ),
                        repeat_obs=np.mean(
                            x[test][mask, :, 2][np.arange(len(p)), truth]
                        ),
                    )
                )
                if r == 2:
                    for q in range(5):
                        inbin = np.minimum((5 * p).astype(int), 4) == q
                        bins.append(
                            dict(
                                model=j,
                                bin=q,
                                options=int(inbin.sum()),
                                expected=p[inbin].sum(),
                                actual=np.eye(3)[truth][inbin].sum(),
                            )
                        )
        prior = post[0]
        param.append(
            dict(
                selected=RET[k],
                effect=b,
                prior=prior @ RET,
                final=post[-1] @ RET,
                shift=abs((post[-1] - prior) @ RET),
                spread=np.sqrt(post[-1] @ (RET - post[-1] @ RET) ** 2),
                peak=post[-1].max(),
            )
        )
        sta = c[test]
        q = sta / sta.sum(-1, keepdims=True)
        p = np.einsum("ni,nijk->njk", post[:-1], q)
        # Proper predictive mixture, not the surprise at the mean retention.
        allq = p[ix, y[test], z[test]]
        evals = np.stack([feedback(sta[:, m], y[test], z[test]) for m in range(3)])
        after = sta.copy()
        after[ix, :, y[test], z[test]] += 1
        before = quiz(sta[:, 2])[1]
        observed = before - quiz(after[:, 2])[1]
        np.savez(
            Path(os.environ["O"]) / f"{i}_observer.npz",
            weights=post,
            pooled=k,
            task="ICT",
            run=run[test] + 1,
            trial=t[test],
            deck=y[test] + 1,
            prior_p=q,
            p_mixture=p,
            outcome=z[test],
            prospective=v[test],
            q_observed=evals[:, 0].T,
            update=evals[:, 1].T,
            surprises=-np.log2(np.c_[evals[2, 0], evals[k, 0], allq]),
            entropy_change=observed,
        )
    scores = pd.DataFrame(rows)
    scores.to_csv(Path(os.environ["O"]) / "private_scores.tsv", sep="\t", index=False)
    save(
        "log_scores",
        [
            dict(period=["first", "second", "both"][r - 1], term=j, **estimate(col))
            for r, g in scores.groupby("run")
            for j, col in g.drop(columns="run").items()
        ],
    )
    save(
        "calibration",
        pd.DataFrame(diagnostics).groupby(["run", "model"]).mean().reset_index(),
    )
    save(
        "probability_bins",
        pd.DataFrame(bins).groupby(["model", "bin"]).sum().reset_index(),
    )
    save(
        "retention",
        [
            dict(term=j, minimum=a.min(), maximum=a.max(), mean=a.mean(), sd=a.std())
            for j, a in pd.DataFrame(param).items()
        ],
    )
    return x, y, cue, who, run, t


if __name__ == "__main__":
    ids = groups()["main"]
    with ProcessPoolExecutor(7) as pool:
        exploration(pool, ids)
    print("Choice done", flush=True)
    validation(ids)
    print("Validation done", flush=True)
