"""Deck-conditional pre-feedback estimates and disagreement diagnostics."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from feedback import check
from archive_bins import programmed
from main_context import original
from study import ICT, put, infer
from manuscript_stats import tsv
from held_choice import predict
from observer_card import adjacent
from deck_data import jackknife


def accumulate(d):
    """C and N include only observed draws before the current outcome."""
    check(
        d.run.is_monotonic_increasing
        and d.groupby("run")
        .trial.apply(lambda x: x.is_monotonic_increasing and x.is_unique)
        .all(),
        "Trial order",
    )
    n = d.groupby("deck").cumcount().to_numpy()
    c = d.groupby(["deck", "outcome"]).cumcount().to_numpy()
    empirical = np.divide(c, n, out=np.full(len(c), 0.25), where=n > 0)
    forecast = (c + 1) / (n + 4)
    p = np.array([programmed(r.deck, r.outcome) / 10 for r in d.itertuples()])
    np.testing.assert_array_equal(n, d.exposure)
    np.testing.assert_allclose(forecast, d.p_prior, atol=1e-10)
    return d.assign(P=p, Q=forecast, E=empirical, U=d.shift_pp, N=n, C=c)


def histories(f):
    d = accumulate(
        pd.concat([tsv(f / f"{ICT}_{j}.tsv") for j in (1, 2)], ignore_index=True)
    )
    return {j: v.reset_index(drop=True) for j, v in d.groupby("run")}


def compare_ranks(d, name):
    i, j = np.triu_indices(len(d), 1)
    deck = d.deck.to_numpy()
    p = d.P.to_numpy()
    v = d[name].to_numpy()
    order = np.sign(p[i] - p[j])
    delta = v[i] - v[j]
    rank = np.where(abs(delta) < 1e-10, 0, np.sign(delta))
    ok = (deck[i] == deck[j]) & (order != 0)
    return i[ok], j[ok], order[ok], rank[ok]


def behavior(f):
    runs = []
    for j, d in histories(f).items():
        v = adjacent(d)
        np.testing.assert_allclose(v.stay_next, d.stay_next, equal_nan=True)
        runs.append(v.dropna(subset=["stay_next"]).assign(subject=f.name))
    return pd.concat(runs, ignore_index=True)


def losses(d):
    t = d.trial.to_numpy() / 40
    base = np.column_stack(
        [
            t,
            t * t,
            d.run,
            d.rt,
            d.fd,
            d.prior,
            d.known,
            d.deck == 2,
            d.deck == 3,
            d.exposure,
            np.log1p(d.exposure),
            pd.get_dummies(d.outcome, drop_first=True).to_numpy(float),
        ]
    )
    y = d.stay_next.to_numpy()
    all_scores = []
    for s in d.subject.unique():
        test = d.subject.eq(s).values
        scores = {}
        for k in ["base", "P", "Q", "E", "PQ", "PE"]:
            a = base if k == "base" else np.column_stack([base, d[list(k)].to_numpy()])
            eta = predict(a[~test], y[~test], a[test])
            scores[k] = np.logaddexp(0, (1 - 2 * y[test]) * eta).mean()
        all_scores.append(scores)
    return pd.DataFrame(all_scores).mean()


def main():
    w, _, first = original()
    runs = [behavior(w / "cache" / s) for s in first.index]
    d = pd.concat(runs, ignore_index=True)
    check(len(d) == 1376 and d.subject.nunique() == 19, "ICT choice support")
    with ProcessPoolExecutor(6) as pool:
        estimates = pd.DataFrame(
            list(pool.map(losses, [d] + [d[d.subject != s] for s in first.index]))
        )
    pairs = [
        ("base", "P"),
        ("base", "Q"),
        ("base", "E"),
        ("P", "Q"),
        ("P", "E"),
        ("P", "PQ"),
        ("Q", "PQ"),
        ("P", "PE"),
        ("E", "PE"),
    ]
    put(
        "choice",
        [
            dict(
                reference=a,
                model=b,
                loss=estimates[b].iloc[0],
                pairs=len(d),
                **jackknife((estimates[a] - estimates[b]).to_numpy()),
            )
            for a, b in pairs
        ],
    )
    rows = []
    for k in ["Q", "E"]:
        for phase in [1, 2]:
            people = []
            for s in first.index:
                d = histories(w / "cache" / s)[phase]
                diff = d[k] - d.P
                _, _, p, q = compare_ranks(d, k)
                people.append(
                    dict(
                        mae=abs(diff).mean(),
                        bias=diff.mean(),
                        large=(abs(diff) >= 0.1 - 1e-10).mean(),
                        first_draw=(d.N == 0).mean(),
                        opposite=(p * q < 0).mean(),
                        ties=(q == 0).mean(),
                        agree=(p * q > 0).mean(),
                        answered=len(d),
                    )
                )
            for name, a in pd.DataFrame(people).items():
                rows.append(dict(label=k, run=phase, metric=name, **infer(a)))
    put("discrepancies", rows)
    print("Choice and history verified", len(first), flush=True)


if __name__ == "__main__":
    main()
