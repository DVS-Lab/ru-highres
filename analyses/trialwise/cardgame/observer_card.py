"""Carry observed outcomes forward; define the next trial on the scheduled clock."""

import os
import datetime as dt
from itertools import combinations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io import loadmat
from bonus_value import LETTERS, comparisons, bonus_values
from evidence import bonus_accuracy
from archive_bins import programmed
from searchlight import label_set
from information_levels import add_frequency
from feedback import check
from prepare import js
from study import A, ICT, KEYS, roots, reader, put


def adjacent(d):
    check(
        d.trial.is_monotonic_increasing and d.trial.is_unique and d.run.nunique() == 1,
        "run boundaries",
    )
    ok = d.trial.diff() == 1
    prior = d.deck.eq(d.deck.shift()).astype(float).where(ok)
    return d.assign(
        prior=prior.fillna(0), known=ok.astype(int), stay_next=prior.shift(-1)
    )


def correct(p):
    key = [
        programmed(i, k) > programmed(j, k)
        for i, j in combinations([1, 2, 3], 2)
        for k in LETTERS
    ]
    return np.where(
        np.isclose(p, 0.5, atol=1e-12, rtol=0), 0.5, (p > 0.5) == key
    ).mean()


def observer(d):
    c = np.ones((3, 4), int)
    rec = []
    for row in d.itertuples():
        j = int(row.deck) - 1
        k = LETTERS.index(row.outcome)
        p = comparisons(c)
        n = c[j].sum() - 4
        empirical = (c[j, k] - 1) / n if n else 0.25
        q = c[j, k] / (n + 4)
        c[j, k] += 1
        post = comparisons(c)
        rec.append(
            dict(
                experienced=empirical,
                forecast=q,
                revision=100 * np.abs(post - p).mean(),
                improved=100 * (correct(post) - correct(p)),
                accuracy=correct(post),
            )
        )
    return pd.DataFrame(rec, index=d.index)


def logcheck(o, w):
    rows = []
    for s in js(w / "groups.json")["screen19"]:
        base = Path(os.environ["BEHAV"]) / s[4:]
        last = None
        for i in (1, 2):
            a = loadmat(base / f"{s[4:]}_GuessingGame{i}.mat", simplify_cells=True)
            time = dt.datetime.strptime(
                a["__header__"].decode().split("Created on:")[-1].strip(),
                "%a %b %d %H:%M:%S %Y",
            )
            z = pd.DataFrame(a["data"])
            duplicate = 0
            if last is not None:
                duplicate = (z.eq(last) | (z.isna() & last.isna())).all(axis=1).sum()
            else:
                start = time
            last = z
            rows.append(
                dict(
                    subject=s,
                    run=i,
                    n=len(z),
                    runtime=a["run_time"],
                    repeated=duplicate,
                    elapsed=(time - start).total_seconds(),
                    beyond=sum(z.decisionphase_onset > a["run_time"]),
                )
            )
    pd.DataFrame(rows).to_csv(o / "timing.tsv", sep="\t", index=False)


def main():
    o, w, *_ = roots()
    logcheck(o, w)
    allrows = []
    diag = []
    metrics = ["programmed", "shift_pp", "surprise_bits", "p_prior", "experienced"]
    for s in js(w / "groups.json")["screen19"]:
        f = w / "cache" / s
        frames = []
        for task, i in KEYS:
            d = reader(f, task, i)
            a = adjacent(d)
            np.testing.assert_allclose(d.stay_next, a.stay_next, equal_nan=True)
            frames.append(a)
        act, ict = [pd.concat(frames[i : i + 2], ignore_index=True) for i in [0, 2]]
        check(act.points.isin([1, 2, 3, 4]).all(), "ACT points")
        ict = add_frequency(ict)
        obs = observer(ict)
        np.testing.assert_allclose(obs.forecast, ict.p_prior)
        np.testing.assert_allclose(obs.revision, ict.shift_pp)
        np.testing.assert_allclose(obs.accuracy.iloc[-1], bonus_accuracy(ict))
        b = bonus_values(ict)
        np.testing.assert_allclose(b, ict[b.columns], atol=1e-8)
        ict = ict.join(obs)
        for i, d in ict.groupby("run"):
            y, _, ret = label_set(d, ICT, metrics)
            for adjusted, v in [(False, d[metrics].corr().values), (True, y.T @ y)]:
                for left, r in combinations(range(len(metrics)), 2):
                    rho = v[left, r]
                    diag.append(
                        dict(
                            adjusted=adjusted,
                            left=metrics[left],
                            right=metrics[r],
                            r=rho,
                            unique_pair=1 - rho**2,
                            condition=np.sqrt((1 + abs(rho)) / (1 - abs(rho))),
                            left_retained=ret[metrics[left]],
                            right_retained=ret[metrics[r]],
                        )
                    )
        allrows.extend([act.assign(subject=s), ict.assign(subject=s)])
    z = pd.concat(allrows, ignore_index=True)
    census = js(Path(os.environ["REFERENCE"]))["census"]
    check([len(z), z.stay_next.notna().sum()] == census[1:], "Census")
    z.to_csv(o / "trials.tsv", sep="\t", index=False)
    put(
        "conditioning",
        pd.DataFrame(diag).groupby(["adjusted", "left", "right"]).mean().reset_index(),
    )
    rows = []
    for (task, i), d in z.groupby(["task", "run"]):
        for key in (
            ["points"]
            if task == A
            else metrics
            + ["evsi_pp", "update_bits", "improved", "accuracy", "legacy_level"]
        ):
            u = d[key]
            rows.append(
                dict(
                    task=task,
                    run=i,
                    metric=key,
                    mean=u.mean(),
                    sd=u.std(),
                    min=u.min(),
                    max=u.max(),
                    below_zero=sum(u < 0),
                    n=len(u),
                )
            )
    put("targets", rows)
    print("Observer and choice alignment verified", len(z))


if __name__ == "__main__":
    main()
