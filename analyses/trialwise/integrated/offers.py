"""Current-study-only verification of purchase and bonus logs; no neural inputs."""

from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.special import expit
from scipy.stats import t
from deck_replay import gain
from persistence_design import cohort
from cardgame.postscan import score
from purchase_dynamics import measures
from summaries import save, estimate
from learning import logfit, quiz


def bridge(x, y, person, features):
    """Final scanner state is a person-level covariate, never a deck offer."""
    loss = []
    n = len(features)
    for i in range(n):
        train = person != i
        scores = []
        for m in (0, 1, 2):
            z = x
            if m:
                u = features[:, m - 1]
                z = np.c_[
                    x, ((u - np.delete(u, i).mean()) / np.delete(u, i).std())[person]
                ]
            design = np.stack([np.zeros_like(z), z], axis=1)
            b = logfit(design[train], y[train])
            s = z[~train] @ b
            log = y[~train] * s - np.logaddexp(0, s)
            scores.append([log.mean(), log[:27].mean(), expit(s).mean()])
        loss.append(scores)
    return np.stack(loss)


def jackscore(full, reduced):
    n = len(full)
    se = np.std(reduced) * np.sqrt(n - 1)
    ci = se * t.ppf(0.975, n - 1)
    return dict(
        n=n,
        mean=full.mean(),
        sem=se,
        low=full.mean() - ci,
        high=full.mean() + ci,
        t=full.mean() / se,
        p=t.sf(abs(full.mean() / se), n - 1) * 2,
    )


def main():
    high = Path(os.environ["HR"])
    ref, d = cohort(
        high / "ExperimentFiles/Behavior",
        Path(os.environ["BRIDGE"]) / "verified",
        "current",
        4,
    )
    roster = json.loads(Path(os.environ["GROUPS_FILE"]).read_text())["screen19"]
    assert set(roster) == set(ref.index)
    root = high / "__fromScanner/ExperimentFiles/BehavioralData"
    vals = []
    xy = []
    features = []
    audit = []
    for person in roster:
        n = person[4:]
        w = loadmat(root / n / f"{n}_wtp.mat", simplify_cells=True)["data"]
        q = loadmat(root / n / f"{n}_BonusGame.mat", simplify_cells=True)
        assert {k for k in q if not k.startswith("_")} == {"accuracy", "trialease"}
        a = score(q["accuracy"], q["trialease"], w)
        assert set(w[0]) == {
            "condition",
            "RT",
            "RT_onset",
            "decisionphase_onset",
            "exchange",
            "price",
            "ITI",
        }
        tab = pd.DataFrame(w)
        assert np.all(np.diff(tab.decisionphase_onset) > 0)
        c = tab.condition.to_numpy()
        b, _, y = measures(c, tab.exchange.to_numpy())
        np.testing.assert_allclose(
            [a["quiz"], -a["wtp"] / 2], [ref.loc[person, "quiz"], y.mean() - 0.5]
        )
        part = d[(d.person == person) & d.state.eq("shown")]
        assert np.isfinite(part.rt).all() and min(part.rt) > 0
        letters = part.query("task=='ICT'")
        count = np.ones((3, 4), int)
        for row in letters.itertuples():
            count[int(row.deck) - 1, "DKXZ".index(row.display)] += 1
        features.append([quiz(count)[1], gain(count, uncertainty=True).mean()])
        time = np.arange(108) / 107 - 0.5
        lag = np.r_[0, y[:-1] - 0.5]
        first = float(ref.loc[person, "ict_first"])
        premium = c - 1.5
        x = np.column_stack(
            [
                np.ones(108),
                premium,
                time,
                premium * time,
                lag,
                np.full(108, first - 0.5),
                time * (first - 0.5),
            ]
        )
        xy.append((x, y.astype(int)))
        a.update(
            info=y.mean(),
            premium=-a["wtp"],
            cheap=y[c == 1].mean(),
            **{
                k: b[k]
                for k in ("slope", "early", "late", "change", "q1", "q2", "q3", "q4")
            },
        )
        a["time_adjusted"] = logfit(
            np.stack([np.zeros_like(x[:, :5]), x[:, :5]], axis=1), y.astype(int)
        )[2]
        vals.append(a)
        audit.append(
            dict(
                ict_first=first,
                act=len(part) - len(letters),
                ict=len(letters),
                wtp=len(tab),
                bonus=len(q["accuracy"]),
                positive_rt=sum(tab.RT > 0),
                median_rt=tab.RT.median(),
                **{f"paid_{i}": sum(tab.price == i) for i in [1, 3, 5, 7]},
            )
        )
    b = pd.DataFrame(vals)
    check = pd.DataFrame(audit)
    assert len(check) == len(roster)
    assert check.wtp.eq(108).all() and check.bonus.eq(12).all()
    shown = d.loc[d.state.eq("shown")]
    np.testing.assert_array_equal(
        check[["act", "ict"]].sum(), shown.task.value_counts().loc[["ACT", "ICT"]]
    )
    np.testing.assert_allclose(b.premium, 2 * b["info"] - 1, atol=1e-12)
    save(
        "postscan_inventory",
        [
            dict(
                metric=k, minimum=v.min(), maximum=v.max(), mean=v.mean(), total=v.sum()
            )
            for k, v in check.items()
        ],
    )
    rows = []
    for name, v in b.items():
        if name in ("wtp", "wtp_first", "wtp_last"):
            continue
        zero = (
            0
            if name
            in (
                "easy_minus_hard",
                "premium",
                "quiz_gap",
                "change",
                "slope",
                "time_adjusted",
            )
            else 0.5
        )
        rows.append(dict(term=name, **estimate(v, zero, True)))
    for r in (7 / 12, 8 / 12):
        rows.append(dict(term="quiz_fixed", **estimate(b.quiz, r, True)))

    def scores(keep):
        pairs = [xy[j] for j in keep]
        x, y = map(np.concatenate, zip(*pairs))
        return bridge(
            x, y, np.repeat(np.arange(len(keep)), 108), np.array(features)[keep]
        )

    u = np.arange(19)
    val = scores(u)
    reduced = np.stack([scores(np.delete(u, j)).mean(0) for j in u])
    for j, k in enumerate(["uncertainty", "expected_gain"], 1):
        for m, period in enumerate(["all", "first27"]):
            rows.append(
                dict(
                    term=k + "_" + period,
                    **jackscore(
                        val[:, j, m] - val[:, 0, m], reduced[:, j, m] - reduced[:, 0, m]
                    ),
                )
            )
    save("preference", rows)
    save(
        "order_sensitivity",
        [
            dict(
                first="ICT" if first else "ACT",
                term=k,
                **estimate(
                    b.loc[check.ict_first == first, k], 0.5 if k == "info" else 0
                ),
            )
            for first in [0, 1]
            for k in ["info", "premium", "slope"]
        ],
    )
    check.to_csv(Path(os.environ["O"]) / "private_inventory.tsv", index=False, sep="\t")
    print("Audited current scanner logs, all purchases and bonus records")


if __name__ == "__main__":
    main()
