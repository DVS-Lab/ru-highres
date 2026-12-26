"""Choice and schedule checks on existing coded logs."""

import numpy as np
import pandas as pd
from value_data import OUT, CARD, estimate, save
from study import A, put
from behavior_intake import observe, stay_slopes
from cohorts import groups
from manuscript_stats import tsv


def main_events():
    d = tsv(CARD / "trials.tsv").rename(
        columns={"subject": "person", "outcome": "display"}
    )
    d["task"] = np.where(d.task == A, "ACT", "ICT")
    d["study"] = "current"
    frames = []
    for (s, task, scan, j), g in d.groupby(["person", "task", "scan", "run"]):
        z = g.set_index("trial").reindex(range(1, 41))
        frames.append(
            z.assign(
                person=s,
                task=task,
                scan=scan,
                run=j,
                study="current",
                side=z.deck,
                state=np.where(z.deck.isna(), "miss", "shown"),
            ).reset_index()
        )
    out = observe(pd.concat(frames), 4)
    x = out[out.state == "shown"]
    np.testing.assert_allclose(x.forecast, x.p_prior)
    np.testing.assert_allclose(x.stay, x.stay_next, equal_nan=True)
    return out


def report_main(d):
    slopes = stay_slopes(d)
    rows = []
    for name in ["main", "paired"]:
        ids = groups()[name]
        for (task, term), g in slopes[slopes.person.isin(ids)].groupby(
            ["task", "term"]
        ):
            rows.append(
                dict(
                    sample=name,
                    task=task,
                    term=term,
                    metric="linear_partial",
                    pairs=g.pairs.sum(),
                    **estimate(g.beta),
                )
            )
        contrast = {}
        for task, g in d[d.eligible & d.person.isin(ids)].groupby("task"):
            high = g.points.ge(3) if task == "ACT" else g.programmed.ge(0.3)
            m = g.groupby(["person", high.rename("high")]).stay.mean().unstack()
            contrast[task] = m[True] - m[False]
            for k, v in [
                ("low", m[False]),
                ("high", m[True]),
                ("difference", contrast[task]),
            ]:
                rows.append(
                    dict(
                        sample=name,
                        task=task,
                        term=k,
                        metric="repetition",
                        pairs=len(g),
                        **estimate(v),
                    )
                )
        rows.append(
            dict(
                sample=name,
                task="ACT-ICT",
                term="interaction",
                metric="repetition",
                **estimate(contrast["ACT"] - contrast["ICT"]),
            )
        )
    return rows


def card_choice(cards):
    records = []
    for (s, j), g in cards.groupby(["subject", "run"]):
        z = g.set_index("trial").reindex(range(1, 46))
        side = z.ishigh
        repeat = (
            side.eq(side.shift())
            .astype(float)
            .where(side.notna() & side.shift().notna())
        )
        eligible = repeat.shift(-1).notna()
        q = z.assign(
            stay=repeat.shift(-1),
            last=z.outcome.shift().fillna(0),
            recent=repeat.fillna(-1),
            position=z.index / 45,
        )
        q = q[eligible].copy()
        q["same_direction"] = (q.digit.gt(5) == q.ishigh).astype(int)
        assert (
            q.loc[q.outcome != 2, "same_direction"]
            .eq(q.loc[q.outcome != 2, "outcome"] == 3)
            .all()
        )
        records.append(q)
    d = pd.concat(records)
    rows = []
    for s, z in d.groupby("subject"):
        rates = z.groupby("outcome").stay.mean()
        adjust = pd.get_dummies(
            z[["run", "ishigh", "last", "recent"]].astype(str),
            drop_first=True,
            dtype=float,
        )
        cov = np.column_stack([np.ones(len(z)), z.position, z.position**2, adjust])
        x = np.column_stack([z.outcome.eq(3), z.outcome.eq(1), cov])
        b = np.linalg.lstsq(x, z.stay, rcond=None)[0]
        if np.linalg.matrix_rank(x) < np.linalg.matrix_rank(cov) + 2:
            b[:2] = np.nan
        rows.append(
            dict(
                subject=s,
                pairs=len(z),
                loss=rates[1],
                neutral=rates[2],
                gain=rates[3],
                GN=rates[3] - rates[2],
                NL=rates[2] - rates[1],
                GL=rates[3] - rates[1],
                GN_adj=b[0],
                NL_adj=-b[1],
                GL_adj=b[0] - b[1],
            )
        )
    a = pd.DataFrame(rows)
    return [dict(term=k, pairs=len(d), **estimate(a[k])) for k in a.columns[2:]]


def schedule(cards):
    order = cards.groupby("trial").outcome.first().sort_index()
    design = np.column_stack(
        [np.eye(3)[order.to_numpy(int) - 1], order.index / 45, (order.index / 45) ** 2]
    )
    x = np.column_stack(
        [
            design,
            pd.get_dummies((order.index - 1) // 9, drop_first=True),
            pd.get_dummies(order.shift().fillna(0), drop_first=True),
        ]
    )
    z = cards.assign(
        block=(cards.trial - 1) // 9,
        previous=order.shift().reindex(cards.trial).fillna(0).to_numpy(),
    )
    out = []
    for group in ["ishigh", "digit", "previous", "block", "run"]:
        for (v, c), r in z.groupby([group, "outcome"]):
            out.append(
                dict(
                    factor=group,
                    level=v,
                    outcome=c,
                    answered=len(r),
                    overlap=sum(r.digit <= 4),
                    mean_position=r.trial.mean(),
                    mean_fd=r.fd.mean(),
                )
            )
    for k in [1, 2, 3]:
        a = cards[cards.outcome == k]
        out.append(
            dict(
                factor="total",
                level=0,
                outcome=k,
                answered=len(a),
                overlap=sum(a.digit <= 4),
                mean_position=a.trial.mean(),
                mean_fd=a.fd.mean(),
                misses=34 * sum(order == k) - len(a),
                rank=np.linalg.matrix_rank(design),
                cols=design.shape[1],
                extended_rank=np.linalg.matrix_rank(x),
                extended_cols=x.shape[1],
            )
        )
    return out


if __name__ == "__main__":
    events = main_events()
    save("common_events", events)
    cards = tsv(OUT / "cards.tsv")
    put("choice_main", report_main(events))
    put("choice_card", card_choice(cards))
    put("schedule", schedule(cards))
    print("Common event rows", len(events))
