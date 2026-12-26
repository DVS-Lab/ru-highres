"""Independent weighted ridge check and exploratory common-schedule timing diagnostics."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from study import A, put
from cohorts import groups
from manuscript_stats import tsv
from value_score import read
from value_data import OUT, estimate, save
from value_ridge import train

LEVELS = {"GN": [3, 2], "NL": [2, 1], "GL": [3, 1], "salience": [3, 1, 2]}


def independent(runs, levels):
    rows = []
    weights = []
    labels = []
    for d, x in runs:
        use = d.outcome.isin(levels).values
        u = d.loc[use]
        y = np.where(u.outcome == levels[-1], -1.0, 1.0)
        w = np.array(
            [
                len(u)
                / ((u.outcome == k).sum() * (4 if len(levels) == 3 and k != 2 else 2))
                for k in u.outcome
            ]
        )
        t = u.trial.to_numpy(float)
        cov = np.column_stack([np.ones(len(y)), u.RT, t, t**2, u.ishigh])
        r = (
            y
            - cov
            @ np.linalg.lstsq(np.sqrt(w[:, None]) * cov, np.sqrt(w) * y, rcond=None)[0]
        )
        rows.append(x[use] - np.average(x[use], weights=w, axis=0))
        weights.append(w)
        labels.append(r / np.sqrt(np.dot(w, r * r)))
    x = np.vstack(rows)
    w = np.hstack(weights)
    sd = np.sqrt(np.average(x**2, axis=0, weights=w))
    sd[sd < 1e-10] = 1
    return (
        Ridge(alpha=x.shape[1], fit_intercept=False, solver="cholesky")
        .fit(x / sd, np.hstack(labels), sample_weight=w)
        .coef_
        / sd
    )


def partial(d, z, k):
    pos = d.trial.to_numpy()
    columns = [
        np.ones(len(d)),
        pos,
        pos**2,
        d.rt,
        d.exposure,
        d.fd,
        pd.get_dummies(d.deck, dtype=float),
    ]
    if k != "points":
        columns.extend([np.log1p(d.exposure), pd.get_dummies(d.outcome, dtype=float)])
    x = np.column_stack(columns)
    y = d[{"points": "points", "U": "shift_pp", "S": "surprise_bits"}[k]]
    a = np.column_stack([y, z])
    b = a - x @ np.linalg.lstsq(x, a, rcond=None)[0]
    return np.corrcoef(b.T)[0, 1:]


def person(s):
    raw, tests, masks = read(s)
    mask = masks["ventral"]

    def center(x):
        y = x[:, mask]
        return y - y.mean(1, keepdims=True)

    src = [(d, center(x)) for d, x in raw]
    schedule = (
        tsv(OUT / "cards.tsv").groupby("trial").outcome.first().sort_index().to_numpy()
    )
    scores = tsv(OUT / "scores.tsv")
    scores = scores[
        (scores.subject == s)
        & (scores.roi == "ventral")
        & (scores.source == "both")
        & (scores.kind == "pattern")
    ]
    val = tsv(OUT / "source.tsv")
    val = val[(val.subject == s) & (val.roi == "ventral") & (val.kind == "pattern")]
    records = []
    for name, levels in LEVELS.items():
        b = independent(src, levels)
        np.testing.assert_allclose(b, train(src, name)[0], atol=1e-10)
        for i, (d, x) in enumerate(src):
            test = src[1 - i]
            pred = test[1] @ independent([(d, x)], levels)
            labels = test[0].outcome
            auc = []
            for k in levels[:-1]:
                keep = labels.isin([k, levels[-1]])
                auc.append(roc_auc_score(labels[keep].eq(k), pred[keep]))
            np.testing.assert_allclose(
                np.mean(auc),
                val[(val.model == name) & (val.train == i + 1)].auc.item(),
                atol=1e-9,
            )
        bank = [b]
        if name in ("GN", "salience"):
            for shift in range(1, 45):
                shifted = [
                    (
                        d.assign(
                            outcome=np.roll(schedule, shift)[d.trial.to_numpy(int) - 1]
                        ),
                        x,
                    )
                    for d, x in src
                ]
                bank.append(train(shifted, name)[0])
        for (task, i), (d, x) in tests.items():
            pred = center(x) @ np.stack(bank).T
            for k in ["points"] if task == A else ["U", "S"]:
                cor = partial(d, pred, k)
                row = scores[
                    (scores.model == name) & (scores.target == k) & (scores.run == i)
                ]
                np.testing.assert_allclose(cor[0], row.adjusted.item(), atol=1e-8)
                if len(bank) > 1:
                    for shift, v in enumerate(cor):
                        records.append(
                            dict(
                                subject=s, model=name, run=i, target=k, shift=shift, r=v
                            )
                        )
    return records


def main():
    with ProcessPoolExecutor(4) as pool:
        x = pd.DataFrame(sum(pool.map(person, groups()["paired"]), []))
    rows = []
    for (name, k), z in x.groupby(["model", "target"]):
        means = z.groupby("shift").r.mean()
        rows.append(
            dict(
                model=name,
                target=k,
                observed=means[0],
                min_other=means.iloc[1:].min(),
                max_other=means.iloc[1:].max(),
                as_extreme=int(sum(abs(means.iloc[1:]) >= abs(means[0]))),
                offsets=44,
            )
        )
    put("alignment_check", rows)
    save("rotated_scores", x)
    scores = tsv(OUT / "scores.tsv")
    y = scores[
        (scores.roi == "ventral")
        & (scores.kind == "pattern")
        & (scores.source == "both")
    ]
    a = (
        y.groupby(["subject", "model", "target"])
        .adjusted.mean()
        .unstack(["model", "target"])
    )
    profile = (
        tsv(OUT / "profile_people.tsv")
        .query("roi=='ventral' and spec=='adjusted'")
        .pivot(index="subject", columns="run")
    )
    link = tsv(OUT / "export" / "regional_stability.tsv").set_index("term")
    for term in ("A", "B"):
        np.testing.assert_allclose(
            profile[term].corr().iloc[0, 1], link.loc[term + "_stability", "estimate"]
        )
    check = []
    for k in ["U", "S", "points"]:
        for name in ["GN", "NL", "GL", "salience"]:
            if k == "S":
                np.testing.assert_allclose(-a[name, k], a[name, "E"])
        for left, right in [
            ("GN", "NL"),
            ("salience", "linear_H"),
            ("linear_H", "linear_V"),
        ]:
            check.append(
                dict(
                    target=k,
                    contrast=left + "-" + right,
                    **estimate(a[left, k] - a[right, k]),
                )
            )
    put("source_context", check)
    print(
        "Checked weighted ridge, held AUCs, orientation, partial correlations, paired stability and all common schedule offsets"
    )


if __name__ == "__main__":
    main()
