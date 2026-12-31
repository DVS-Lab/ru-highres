"""Explain differences in next-deck repetition between the two feedback designs."""

import argparse
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from feedback import check
from manuscript_stats import interval
from persistence_design import (
    cohort,
    measures,
    nuisance,
    residual,
    standard,
    transitions,
)
from persistence_replay import replay, thin
from purchase_learning import gap


def jackknife(value, deleted):
    n = len(deleted)
    se = np.std(deleted, ddof=0) * np.sqrt(n - 1)
    half = t.ppf(0.975, n - 1) * se
    return dict(
        n=n,
        mean=value,
        low=value - half,
        high=value + half,
        p=2 * t.sf(abs(value / se), n - 1),
        delete_min=min(deleted),
        delete_max=max(deleted),
    )


def pooled(samples, features, labels):
    """Partial out individual nuisance slopes; infer common effects by person deletion."""
    moments = []
    for d in samples:
        h, x, y = features(d)
        r = residual(x, h)
        moments.append(np.column_stack([r.T @ r, r.T @ y]))
    a = np.stack(moments)
    total = a.sum(0)

    def solve(m):
        check(
            np.all(np.linalg.eigvalsh(m[..., :-1]) > 1e-9), "Unidentified pooled model"
        )
        return np.linalg.solve(m[..., :-1], m[..., -1, None])[..., 0]

    full, delete = solve(total), solve(total - a)
    return [
        dict(metric=name, **jackknife(c @ full, delete @ c))
        for name, c in labels.items()
    ]


def design(d, by):
    p = (
        d[d.pair]
        if by in ("visibility", "omission", "triplet_start")
        else d[d.eligible]
    )
    if by == "triplet_start":
        p = p[p.trial % 3 == 1]
    bits = d[d.eligible].surprise
    z = (p.draw_bits.to_numpy() - bits.mean()) / bits.std(ddof=1)
    f = p.fixed.to_numpy(float)
    h = nuisance(p)
    if by == "main":
        return h, z[:, None], p.repeat_deck.to_numpy()
    if by == "position":
        return (
            np.column_stack([h, f]),
            np.column_stack([z, z * f]),
            p.repeat_deck.to_numpy(),
        )
    if by == "joint":
        u = standard(-np.log2(p.programmed))
        return (
            np.column_stack([h, f]),
            np.column_stack([z, z * f, u, u * f]),
            p.repeat_deck.to_numpy(),
        )
    if by == "omission" or by == "triplet_start":
        return (
            np.column_stack([h, f]),
            p.state.eq("shown").to_numpy(float)[:, None],
            p.repeat_deck.to_numpy(),
        )
    if by == "run":
        g = p.run.eq(2).to_numpy(float)
    elif by == "visibility":
        g = p.state.eq("shown").to_numpy(float)
    else:
        g = p.previous.eq(0).to_numpy(float)
    return (
        np.column_stack([h, f, g, f * g]),
        np.column_stack([z, z * g, z * f, z * f * g]),
        p.repeat_deck.to_numpy(),
    )


def pooled_checks(samples, old):
    rows = pooled(samples, lambda d: design(d, "main"), {"pooled": [1]})
    if old:
        rows += pooled(
            samples,
            lambda d: design(d, "position"),
            {"moved": [1, 0], "fixed": [1, 1], "interaction": [0, 1]},
        )
        rows += pooled(
            samples, lambda d: design(d, "omission"), {"shown_minus_hidden": [1]}
        )
        rows += pooled(
            samples,
            lambda d: design(d, "triplet_start"),
            {"shown_minus_hidden_first_slot": [1]},
        )
        rows += pooled(
            samples,
            lambda d: design(d, "joint"),
            {
                "position_history_joint": [0, 1, 0, 0],
                "position_programmed_joint": [0, 0, 0, 1],
            },
        )
        for key, a, b in [
            ("run", "run1", "run2"),
            ("visibility", "hidden", "shown"),
            ("novel", "familiar", "novel"),
        ]:
            rows += pooled(
                samples,
                lambda d: design(d, key),
                {
                    "position_" + a: [0, 0, 1, 0],
                    "position_" + b: [0, 0, 1, 1],
                    "position_by_" + key: [0, 0, 0, 1],
                },
            )
    return rows


def estimate(x):
    x = np.asarray(x)
    deleted = (x.sum() - x) / (len(x) - 1)
    return dict(
        **interval(x),
        median=np.median(x),
        delete_min=deleted.min(),
        delete_max=deleted.max(),
    )


def difference(current, original):
    a, b = np.asarray(current), np.asarray(original)
    x = np.r_[a, b]
    delta = gap(x, np.arange(len(x)) < len(a))
    deleted = np.r_[
        (a.sum() - a) / (len(a) - 1) - b.mean(), a.mean() - (b.sum() - b) / (len(b) - 1)
    ]
    return dict(
        **delta,
        n_current=len(a),
        n_original=len(b),
        delete_min=deleted.min(),
        delete_max=deleted.max(),
    )


def order_gap(a, b):
    # Equal-weight task orders, Welch-Satterthwaite uncertainty across four cells.
    terms = [
        (sign, group.adjusted)
        for sign, u in [(1, a), (-1, b)]
        for _, group in u.groupby("ict_first")
    ]
    check(len(terms) == 4, "Missing task order")
    beta = sum(s * v.mean() / 2 for s, v in terms)
    var = np.array([v.var(ddof=1) / len(v) / 4 for _, v in terms])
    df = var.sum() ** 2 / sum(
        q * q / (len(v) - 1) for q, (_, v) in zip(var, terms, strict=True)
    )
    se = np.sqrt(var.sum())
    half = t.ppf(0.975, df) * se
    return dict(
        difference=beta,
        low=beta - half,
        high=beta + half,
        p=2 * t.sf(abs(beta / se), df),
        n_current=len(a),
        n_original=len(b),
    )


def sim_summary(key, draws, observed=None):
    check(np.isfinite(draws).all(), "Invalid replay")
    q = np.quantile(draws, [0.025, 0.975])
    out = dict(
        metric=key,
        draws=len(draws),
        mean=draws.mean(),
        sd=draws.std(ddof=1),
        q025=q[0],
        q975=q[1],
    )
    if observed is not None:
        out.update(
            observed=observed,
            tail=(1 + sum(abs(draws) >= abs(observed))) / (len(draws) + 1),
        )
        out["two_tails"] = min(
            1,
            2
            * (1 + min(sum(draws >= observed), sum(draws <= observed)))
            / (len(draws) + 1),
        )
    return out


def simulate(groups, obs, draws):
    results, logs = [], {}
    for k, samples in groups.items():
        name = "original" if k == 3 else "current"
        rng = np.random.default_rng([301226, k])
        sim = defaultdict(list)
        for d in samples:
            for key, v in replay(d, k, draws, rng).items():
                sim[key].append(v)
            for schedule in (3, 4):
                v = replay(d, schedule, draws, rng, common=True)
                sim["common" + str(schedule)].append(v["slope"])
            if k == 4:
                sim["thin"].append(thin(d, draws, rng))
        for key, items in sim.items():
            value = np.mean(items, axis=0)
            label = name + "_" + key
            logs[label] = value
            target = {"slope": "adjusted", "interaction": "fixed_minus_moved"}.get(key)
            results.append(
                sim_summary(label, value, obs[name][target].mean() if target else None)
            )
        if k == 4:
            average = np.mean(sim["thin"], axis=1)
            obs[name]["thinned"] = average
            obs[name]["thinning_shift"] = average - obs[name].adjusted
    null = logs["current_slope"] - logs["original_slope"]
    observed = obs["current"].adjusted.mean() - obs["original"].adjusted.mean()
    results.append(sim_summary("gap", null, observed))
    return results, logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("earlier", "highres", "verified", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    os.umask(0o077)
    check(args.draws >= 100, "Insufficient replays")
    tables = defaultdict(list)
    groups, obs, private = {}, {}, []
    for k, name, root in [(3, "original", args.earlier), (4, "current", args.highres)]:
        ref, d = cohort(root, args.verified, name, k)
        groups[k] = []
        for task, term in [("ACT", "points"), ("ICT", "surprise")]:
            rows, support = [], []
            for person, g in d[d.task.eq(task)].groupby("person"):
                sample = transitions(g, k)
                if task == "ICT":
                    groups[k].append(sample)
                record, n = measures(sample, k)
                rows.append(
                    dict(person=person, ict_first=ref.at[person, "ict_first"], **record)
                )
                support.append(n)
            for col, counts in pd.DataFrame(support).items():
                tables["support"].append(
                    dict(
                        study=name,
                        task=task,
                        subset=col,
                        total=counts.sum(),
                        minimum=counts.min(),
                        maximum=counts.max(),
                    )
                )
            u = pd.DataFrame(rows).set_index("person")
            check(u.notna().all().all(), "Missing participant estimates")
            for how in ("adjusted", "raw"):
                np.testing.assert_allclose(
                    u[how], ref.loc[u.index, how + "_" + term], atol=1e-9, rtol=0
                )
            if task == "ACT":
                act = u
            else:
                if k == 3:
                    u["position_ICT_minus_ACT"] = (
                        u.fixed_minus_moved - act.fixed_minus_moved
                    )
                obs[name] = u
            private.append((name, task, u))
        for record in pooled_checks(groups[k], k == 3):
            tables["pooled"].append(dict(study=name, **record))
    tables["simulation"], logs = simulate(groups, obs, args.draws)
    for name, task, u in private:
        for key in u.columns.drop("ict_first"):
            tables["slopes"].append(
                dict(study=name, task=task, metric=key, **estimate(u[key]))
            )
        for order, part in u.groupby("ict_first"):
            tables["order"].append(
                dict(study=name, task=task, ict_first=order, **estimate(part.adjusted))
            )
    cur, old = obs["current"], obs["original"]
    for key in cur.columns.intersection(old.columns).drop("ict_first"):
        if key.endswith("_ess"):
            continue
        tables["gaps"].append(dict(metric=key, **difference(cur[key], old[key])))
    for key, a, b in [
        ("current_minus_fixed", cur.adjusted, old.fixed),
        ("current_minus_moved", cur.adjusted, old.moved),
        ("matched_context", cur.after_shown, old.fixed_after_shown),
        ("thinned_minus_original", cur.thinned, old.adjusted),
    ]:
        tables["gaps"].append(dict(metric=key, **difference(a, b)))
    points = {name: u.adjusted for name, task, u in private if task == "ACT"}
    tables["gaps"].append(
        dict(metric="ACT_points", **difference(points["current"], points["original"]))
    )
    tables["gaps"].append(
        dict(
            metric="points_minus_surprise",
            **difference(
                points["current"] - cur.adjusted, points["original"] - old.adjusted
            ),
        )
    )
    tables["gaps"].append(dict(metric="order_balanced", **order_gap(cur, old)))
    args.output.mkdir(mode=0o700, exist_ok=False)
    out = args.output / "aggregate"
    out.mkdir()
    for name, task, u in private:
        u.to_csv(args.output / f"{name}_{task}.tsv", sep="\t")
    pd.DataFrame(logs).to_csv(args.output / "replays.tsv", sep="\t", index=False)
    for key, records in tables.items():
        pd.DataFrame(records).to_csv(out / f"{key}.tsv", sep="\t", index=False)
    print(
        "Verified original and current estimates; completed",
        args.draws,
        "replays per condition.",
    )


if __name__ == "__main__":
    main()
