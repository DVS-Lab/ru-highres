"""Fixed-penalty held-person-out prediction; no calibration on held choices."""

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from study import A, ICT, roots, put, infer
from manuscript_stats import tsv
from feedback import check


def predict(x, y, t):
    sd = x.std(0)
    sd[sd < 1e-9] = 1
    a = np.column_stack([np.ones(len(x)), (x - x.mean(0)) / sd])
    b = np.column_stack([np.ones(len(t)), (t - x.mean(0)) / sd])

    def cost(w):
        eta = a @ w
        penalty = w.copy()
        penalty[0] = 0
        return np.logaddexp(
            0, (1 - 2 * y) * eta
        ).sum() + 0.5 * penalty @ penalty, a.T @ (expit(eta) - y) + penalty

    result = minimize(
        cost,
        np.zeros(a.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    check(result.success, "LOPO convergence")
    return b @ result.x


def main():
    o, *_ = roots()
    d = tsv(o / "choice.tsv")
    for k in ["shift_pp", "surprise_bits", "programmed", "rt", "fd", "exposure"]:
        d[k] = d.groupby(["subject", "task", "run"])[k].transform(
            lambda x: (x - x.mean()) / x.std()
        )
    d = d[d.stay_next.notna()]
    records = []
    for term in ["shift_pp", "surprise_bits", "programmed"]:
        for cohort, frame in [("main", d), ("paired", d[d.pattern.notna()])]:
            a = frame.task.eq(A).values.astype(float)
            t = frame.trial.values / 40
            u = np.column_stack(
                [
                    frame.run,
                    t,
                    t * t,
                    frame.prior,
                    frame.known,
                    frame.deck == 2,
                    frame.deck == 3,
                    frame.rt,
                    frame.fd,
                    frame.exposure,
                ]
            )
            bp = np.column_stack(
                [
                    a,
                    a[:, None] * u,
                    (1 - a[:, None]) * u,
                    frame.points == 2,
                    frame.points == 3,
                    frame.points == 4,
                    frame[term].fillna(0),
                ]
            )

            def both(k):
                z = frame[k].to_numpy()
                return np.column_stack([z * a, z * (1 - a)])

            models = {
                "base": bp,
                "means": np.column_stack([bp, both("ventral"), both("anterior")]),
            }
            if cohort == "paired":
                models.update(
                    pattern=np.column_stack([bp, both("pattern")]),
                    beyond=np.column_stack([models["means"], both("pattern")]),
                    decision=np.column_stack([bp, both("decision_adjusted")]),
                )
            y = frame.stay_next.values
            for s in frame.subject.unique():
                out = frame.subject.eq(s).values
                losses = {}
                for name, x in models.items():
                    pred = predict(x[~out], y[~out], x[out])
                    losses[name] = np.logaddexp(0, (1 - 2 * y[out]) * pred)
                for name, loss in losses.items():
                    if name == "base":
                        continue
                    ref = "means" if name == "beyond" else "base"
                    for task, idx in [
                        ("both", np.ones(out.sum(), bool)),
                        (A, a[out] == 1),
                        (ICT, a[out] == 0),
                    ]:
                        records.append(
                            dict(
                                subject=s,
                                model=name,
                                task=task,
                                cohort=cohort,
                                term=term,
                                base=losses[ref][idx].mean(),
                                loss=loss[idx].mean(),
                                gain=(losses[ref][idx] - loss[idx]).mean(),
                            )
                        )
    z = pd.DataFrame(records)
    z.to_csv(o / "individual_loss.tsv", index=False, sep="\t")
    keys = ["model", "task", "cohort", "term"]
    put(
        "prediction",
        [
            dict(zip(keys, k), base=u.base.mean(), loss=u.loss.mean(), **infer(u.gain))
            for k, u in z.groupby(keys)
        ],
    )
    print("Held person predictions complete")


if __name__ == "__main__":
    main()
