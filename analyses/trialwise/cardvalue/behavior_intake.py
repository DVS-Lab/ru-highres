"""Validated cross-study behavioral intake. No neural data or guessed outcome labels."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.integrate import quad
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 261226


def require(ok, message):
    if not ok:
        raise ValueError(message)


def observe(d, k):
    # Keep every scheduled row. A choice can be repeated even on a no-feedback trial.
    require(
        k in (3, 4) and d.study.notna().all() and len(d.study.unique()) == 1,
        "Do not pool studies",
    )
    require(
        d[["person", "scan", "trial", "task", "run"]].notna().all().all(), "Missing key"
    )
    require(
        {"side", "rt", "legacy_level"} <= set(d),
        "Preserve side, RT and historical coding",
    )
    size = 36 if k == 3 else 40
    size_by = d.groupby(["person", "scan"]).size()
    require(
        (size_by == size).all() and (size_by.groupby(level=0).size() == 4).all(),
        "Incomplete physical run",
    )
    require(not d.duplicated(["person", "scan", "trial"]).any(), "duplicate")
    require(set(d.task) == {"ACT", "ICT"} and d.person.notna().all(), "task or linkage")
    require(d.state.isin(["miss", "omission", "shown"]).all(), "unknown state")
    require(
        d.deck.isna().equals(d.state.eq("miss"))
        and d.display.isna().equals(d.state.ne("shown")),
        "invalid display or choice",
    )
    require(d.deck.dropna().isin([1, 2, 3]).all(), "deck")
    records = []
    for (s, task), t in d.sort_values(["scan", "trial"]).groupby(["person", "task"]):
        require(t.scan.nunique() == 2 and t.run.nunique() == 2, "task runs")
        counts = Counter()
        for i, (scan, r) in enumerate(t.groupby("scan"), 1):
            require(
                r.trial.tolist() == list(range(1, size + 1)) and r.run.eq(i).all(),
                "trial order",
            )
            last = None
            for a, nxt in zip(
                r.to_dict("records"), r.deck.tolist()[1:] + [np.nan], strict=True
            ):
                deck = a["deck"]
                seen = sum(v for (j, letter), v in counts.items() if j == deck)
                delivered = a["state"] == "shown"
                row = dict(
                    a,
                    exposure=seen,
                    eligible=bool(delivered and pd.notna(nxt)),
                    stay=float(deck == nxt) if delivered and pd.notna(nxt) else np.nan,
                    previous_repeat=float(deck == last)
                    if pd.notna(last) and pd.notna(deck)
                    else np.nan,
                )
                last = deck
                if delivered:
                    y = str(a["display"])
                    require(
                        y in list(("1234" if task == "ACT" else "DKXZ")[:k]),
                        "wrong symbol",
                    )
                    c = counts[deck, y]
                    q = (c + 1) / (seen + k)
                    row.update(
                        previous=c,
                        forecast=q,
                        surprise=-np.log2(q),
                        points=float(y) if task == "ACT" else np.nan,
                    )
                    counts[deck, y] += 1
                records.append(row)
    return (
        pd.DataFrame(records)
        .sort_values(["person", "scan", "trial"])
        .reset_index(drop=True)
    )


def stay_slopes(d):
    rows = []
    for (s, task), g in d[d.eligible].groupby(["person", "task"]):
        p = g.trial.to_numpy() / 40
        nuisance = np.column_stack(
            [
                np.ones(len(g)),
                g.run,
                p,
                p * p,
                g.exposure,
                np.log1p(g.exposure),
                g.previous_repeat.fillna(0),
                g.previous_repeat.isna(),
                pd.get_dummies(g.deck, drop_first=True),
            ]
        )
        for k in ["points"] if task == "ACT" else ["surprise", "programmed"]:
            if k not in g or not g[k].notna().all():
                continue
            x = g[k].to_numpy(float)
            x = x - nuisance @ np.linalg.lstsq(nuisance, x, rcond=None)[0]
            rows.append(
                dict(
                    person=s,
                    task=task,
                    term=k,
                    pairs=len(g),
                    beta=(x @ g.stay) / (x @ x) if x @ x > 1e-9 else np.nan,
                )
            )
    return pd.DataFrame(rows)


def evidence(counts, left, r, y):
    def shapes(deck):
        return counts[deck, y] + 1, 2 + sum(
            v for (j, z), v in counts.items() if j == deck and z != y
        )

    a, b = shapes(left)
    c, d = shapes(r)
    # Integrate the posterior probability that the left deck wins the comparison.
    from scipy.special import betainc, betaln
    from math import exp, log, log1p

    prob = quad(
        lambda p: exp((a - 1) * log(p) + (b - 1) * log1p(-p) - betaln(a, b))
        * betainc(c, d, p),
        0,
        1,
    )[0]
    return 2 * prob - 1, sum((a, b)) - sum((c, d))


def quiz_features(d, pref, answers):
    history = {}
    require(
        set(answers.person) <= set(d.person)
        and pref.person.is_unique
        and answers.person.nunique() >= 4,
        "linkage or too few people for held-out refits",
    )
    keys = set((a, b, k) for a, b in combinations([1, 2, 3], 2) for k in "DKX")
    for s, z in d[d.task == "ICT"].groupby("person"):
        if s not in set(answers.person):
            continue
        g = z[z.state == "shown"]
        c = Counter(zip(g.deck, g.display))
        f = pref[pref.person == s]
        require(
            len(f) == 1 and f.resolved.iloc[0] in ["ACT", "ICT", "none"],
            "Verify the preference draw",
        )
        if f.resolved.iloc[0] == "ICT":
            a = f.iloc[0]
            require(
                a.deck in (1, 2, 3) and a.display in list("DKX"), "Unverified reveal"
            )
            c[a.deck, a.display] += 1
        history[s] = c
    records = []
    for s, r in answers.groupby("person"):
        require(
            len(r) == 9
            and {
                (min(t.left, t.right), max(t.left, t.right), t.letter)
                for t in r.itertuples()
            }
            == keys,
            "incomplete quiz",
        )
        for a in r.itertuples():
            require(
                a.answer in [a.left, a.right] and a.correct in [a.left, a.right],
                "invalid response",
            )
            value, expo = evidence(history[s], a.left, a.right, a.letter)
            sign = 1 if a.left < a.right else -1
            key = f"{min(a.left, a.right)}_{max(a.left, a.right)}_{a.letter}"
            records.append(
                dict(
                    person=s,
                    item=key,
                    left_first=sign,
                    choice=int(a.answer == a.left),
                    truth=int(a.correct == a.left),
                    value=value,
                    exposure=expo,
                    objective=a.correct,
                    conflict=value * (1 if a.correct == a.left else -1) < -1e-9,
                )
            )
    t = pd.DataFrame(records)
    require(
        t.groupby("item").objective.nunique().eq(1).all(), "inconsistent answer key"
    )
    return t


def quiz_errors(t):
    decisive = t.loc[t.value.abs() > 1e-9].copy()
    decisive["mistake"] = decisive.choice.ne(decisive.truth)
    decisive["followed_history"] = decisive.choice.eq(decisive.value.gt(0))
    return (
        decisive.groupby(["person", "conflict"])
        .agg(
            questions=("choice", "size"),
            errors=("mistake", "sum"),
            followed_history=("followed_history", "mean"),
        )
        .reset_index()
    )


def quiz_fit(t):
    # Fixed item utility times left/right orientation, plus an intercept for side.
    base = pd.get_dummies(t.item, dtype=float).values * t.left_first.values[:, None]
    y = t.choice.to_numpy()
    own = t.value.to_numpy()
    result = []
    for i, j in LeaveOneGroupOut().split(base, y, t.person):
        require(len(np.unique(y[i])) == 2, "no training variation")
        train = t.iloc[i]
        people = sorted(train.person.unique())
        # Donor mapping never uses the held person's history or choices in training.
        donor = dict(zip(people, people[1:] + people[:1]))
        donor[t.person.iloc[j[0]]] = people[0]
        h = (train.value * train.left_first).groupby([train.person, train.item]).first()
        other = np.array(
            [h.loc[(donor[a.person], a.item)] * a.left_first for a in t.itertuples()]
        )
        data = dict(
            base=base,
            own=np.column_stack([base, own]),
            exposure=np.column_stack([base, t.exposure]),
            combined=np.column_stack([base, t.exposure, own]),
            other=np.column_stack([base, other]),
        )
        row = dict(person=t.person.iloc[j[0]])
        for label, x in data.items():
            model = make_pipeline(
                StandardScaler(), LogisticRegression(C=1, max_iter=2000)
            )
            model.fit(x[i], y[i])
            z = model.decision_function(x[j])
            row[label] = np.mean(np.logaddexp(0, z) - y[j] * z)
        result.append(row)
    return pd.DataFrame(result).set_index("person")


def quiz_inference(t):
    def effects(z):
        f = quiz_fit(z)
        return np.array(
            [
                (f.base - f.own).mean(),
                (f.exposure - f.combined).mean(),
                (f.other - f.own).mean(),
            ]
        )

    v = effects(t)
    jack = np.stack([effects(t[t.person != s]) for s in t.person.unique()])
    n = len(jack)
    se = np.sqrt((n - 1) / n * ((jack - jack.mean(0)) ** 2).sum(0))
    from scipy.stats import t as student

    h = student.ppf(0.975, n - 1) * se
    return pd.DataFrame(
        dict(
            term=["own_vs_item", "own_beyond_exposure", "own_vs_other"],
            n=n,
            gain=v,
            low=v - h,
            high=v + h,
        )
    )


def fixture(n=6, k=3):
    rng = np.random.default_rng(SEED)
    events = []
    pref = []
    quiz = []
    for s in range(n):
        pref.append(dict(person=s, resolved="ICT", deck=1, display="D"))
        for scan in range(1, 5):
            act = scan % 2 == 1
            for trial in range(1, 37 if k == 3 else 41):
                deck = int(rng.integers(1, 4))
                state = (
                    "miss"
                    if trial == 2
                    else "omission"
                    if k == 3 and trial % 3 == 0
                    else "shown"
                )
                display = (
                    rng.choice(list(("1234" if act else "DKXZ")[:k]))
                    if state == "shown"
                    else None
                )
                events.append(
                    dict(
                        study="fixture",
                        person=s,
                        task="ACT" if act else "ICT",
                        scan=scan,
                        run=(scan + 1) // 2,
                        trial=trial,
                        state=state,
                        display=display,
                        deck=deck if state != "miss" else np.nan,
                        side=deck if state != "miss" else np.nan,
                        rt=0.5,
                        legacy_level=np.nan,
                    )
                )
        for a, b in combinations([1, 2, 3], 2):
            for y in "DKX":
                left, r = rng.permutation([a, b])
                quiz.append(
                    dict(
                        person=s,
                        left=left,
                        right=r,
                        letter=y,
                        correct=a,
                        answer=rng.choice([a, b]),
                    )
                )
    return tuple(map(pd.DataFrame, (events, pref, quiz)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--intake", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        require(not args.intake and not args.output, "synthetic only")
        d, p, q = fixture()
        y = observe(d, 3)
        print(
            "Synthetic",
            len(y),
            len(stay_slopes(y)),
            len(quiz_inference(quiz_features(y, p, q))),
        )
        return
    require(
        args.intake and args.output, "pass --dry-run or private intake and new output"
    )
    os.umask(0o077)
    args.output.mkdir(mode=0o700)

    def read(k):
        return pd.read_csv(
            args.intake / (k + ".tsv"), sep="\t", dtype={"person": str, "display": str}
        )

    def write(k, d):
        d.to_csv(args.output / (k + ".tsv"), index=False, sep="\t", mode="x")

    if (args.intake / "totals.tsv").exists():
        totals = read("totals")
        require(
            totals.person.notna().all()
            and totals.person.is_unique
            and totals.correct.isin(range(10)).all(),
            "invalid totals",
        )
        write("accuracy", totals.assign(accuracy=totals.correct / 9))
    if not (args.intake / "events.tsv").exists():
        require((args.intake / "totals.tsv").exists(), "no verified records")
        return
    d = observe(read("events"), 3)
    write("observed", d)
    write("repeat", stay_slopes(d))
    if (args.intake / "answers.tsv").exists():
        t = quiz_features(d, read("preference"), read("answers"))
        write("evidence", t)
        write("mistakes", quiz_errors(t))
        write("held", quiz_fit(t).reset_index())
        write("summary", quiz_inference(t))


if __name__ == "__main__":
    main()
