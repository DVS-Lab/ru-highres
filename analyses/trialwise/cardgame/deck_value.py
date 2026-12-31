"""Pre-choice sampling in both ICT experiments. Keep all outputs private."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from bonus_value import expected_gain
from deck_choice_fit import design, direct, validate, weight
from deck_learning import held_out
from deck_strategy import histories
from deck_value_checks import recovery, replay, statistic, summarize
from feedback import check
from manuscript_stats import interval
from persistence_design import cohort
from prospective import decisions, features, pre_draw, center
from purchase_learning import gap
from transfer import ICT


def verify(previous, ds, vs):
    ref = pd.read_csv(previous, sep="\t", index_col=0)
    check(
        set(ref.index) == {d.person for d in ds} and ref.index.is_unique,
        "Choice reference",
    )
    samples = []
    for d, v in zip(ds, vs, strict=True):
        c = pre_draw(d, d.letters)
        np.testing.assert_allclose([expected_gain(a) for a in c], v["evsi"], atol=1e-9)
        frame = pd.DataFrame(
            dict(
                run=d.run + 1,
                trial=d.slot + 1,
                deck=d.y + 1,
                outcome=["DKXZ"[k] for k in d.letters],
            )
        )
        h, _ = histories(frame, ICT)
        repeat = np.zeros_like(d.exposed)
        i = np.flatnonzero(d.prior_shown)
        repeat[i, d.y[i - 1]] = 1
        n = d.exposed
        old = np.concatenate(
            [
                np.broadcast_to(np.eye(3), (len(n), 3, 3)),
                repeat[:, :, None],
                np.stack([n, np.log1p(n), 1 / (4 + n), np.zeros_like(n)], axis=2),
                h[:, :, :-1],
                np.stack(
                    [
                        v["entropy"],
                        (c / c.sum(2, keepdims=True)) @ np.arange(1, 5),
                        v["evsi"],
                    ],
                    axis=2,
                ),
            ],
            axis=2,
        )
        samples.append((center(old), d.y))
    p = samples[0][0].shape[-1]
    for i, ((base, _), (full, _)) in held_out(samples, -1, (p - 1, p)):
        np.testing.assert_allclose(
            (full - base).mean(), ref.loc[ds[i].person, "evsi_gain"], atol=1e-6, rtol=0
        )


def sensitivity(ds, vs):
    out = {}
    for key in [
        "seen1",
        "seen3",
        "initial",
        "run1",
        "run2",
        "post",
        "logevsi",
        "history",
        "early",
        "raw",
        "bank",
        "triplet",
        "block",
        "quiz_seen",
        "unseen",
        "least_habit",
        "quiz_habit",
        "least_post",
    ]:
        if key in ("bank", "triplet") and ds[0].k == 4:
            continue
        xs, ys = [], []
        for d, v in zip(ds, vs, strict=True):
            m = d.exposed.min(1)
            mask = {
                "seen1": m >= 1,
                "seen3": m >= 3,
                "initial": m == 0,
                "run1": d.run == 0,
                "run2": d.run == 1,
                "post": d.prior_shown,
                "quiz_seen": m >= 1,
            }.get(key, m >= 0)
            term = key if key in ("bank", "triplet", "logevsi") else "evsi"
            x = design(v, "base", term)
            if key == "early":
                x = design(v, "block", "evsi", "early")
            if key == "block":
                x = design(v, "block", "evsi")
            if key == "history":
                x = design(v, "history", "evsi")
            if key == "raw":
                x = x[:, :, -1:]
            if key == "quiz_seen":
                x = design(v, "base", "quiz_bits")
            if key == "unseen":
                x = center(v["novel"])[:, :, None]
            if key in ("least_habit", "least_post", "quiz_habit"):
                x = design(v, "habit", "quiz_bits" if key == "quiz_habit" else "least")
                if key == "least_post":
                    mask = m > 0
            xs.append(x[mask])
            ys.append(d.y[mask])
        out[key] = dict(**weight(xs, ys), trials=sum(map(len, ys)))
    return out


def diff(a, b):
    v = np.array([u["se"] ** 2 for u in [a, b]])
    degrees = v.sum() ** 2 / np.sum(v**2 / np.array([a["n"] - 1, b["n"] - 1]))
    se = np.sqrt(v.sum())
    q = t.ppf(0.975, degrees) * se
    beta = a["mean"] - b["mean"]
    return dict(
        mean=beta, low=beta - q, high=beta + q, p=2 * t.sf(abs(beta / se), degrees)
    )


def publish(out, rows, name):
    pd.DataFrame(rows).to_csv(out / (name + ".tsv"), sep="\t", index=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("earlier", "highres", "bridge", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    os.umask(0o077)
    check(
        args.draws >= 100 and args.draws % 20 == 0,
        "Use at least 100 draws in blocks of 20",
    )
    args.output.mkdir(mode=0o700, exist_ok=False)
    out = args.output / "aggregate"
    out.mkdir()
    tables = defaultdict(list)
    estimates, persons = {}, {}
    with ProcessPoolExecutor(args.workers) as workers:
        for k, name, root in [
            (3, "original", args.earlier),
            (4, "current", args.highres),
        ]:
            ref, d = cohort(root, args.bridge / "verified", name, k)
            groups = [decisions(g, k) for _, g in d[d.task.eq("ICT")].groupby("person")]
            vals = [features(d) for d in groups]
            if k == 4:
                verify(args.bridge / "inputs/choice.tsv", groups, vals)
                print(
                    "Verified current EVSI and held-person model against archive",
                    flush=True,
                )
            data = pd.DataFrame(
                [direct(a, b) for a, b in zip(groups, vals, strict=True)],
                index=pd.Index([d.person for d in groups], name="person"),
            )
            check(data.notna().all().all(), "Incomplete observations")
            print(
                name,
                len(groups),
                "participants",
                data["all"].sum(),
                "choices",
                flush=True,
            )
            futures = [
                workers.submit(replay, (groups, 20, [270101, k, i]))
                for i in range(args.draws // 20)
            ]
            test = workers.submit(recovery, groups, vals, 200, [270102, k])
            for key, col in data.items():
                if (
                    key.endswith(("_count", "_n", "_repeats", "_disagree"))
                    or key == "all"
                ):
                    tables["support"].append(
                        dict(
                            study=name,
                            metric=key,
                            total=col.sum(),
                            minimum=col.min(),
                            maximum=col.max(),
                        )
                    )
                    continue
                refval = 1 / 3 if key.endswith(("_top", "_tie_credit")) else 0
                if col.std() > 1e-12:
                    stats = interval(col, refval)
                    if not key.endswith(("_top", "_tie_credit", "_premium", "_excess")):
                        stats = {a: stats[a] for a in ["n", "mean", "low", "high"]}
                    tables["preference"].append(dict(study=name, metric=key, **stats))
                else:
                    tables["preference"].append(
                        dict(study=name, metric=key, n=len(col), mean=col.mean())
                    )
            fit, people = validate(groups, vals)
            for key, x in people.items():
                data[key] = x
            data["ict_first"] = ref.ict_first
            data.to_csv(args.output / (name + ".tsv"), sep="\t")
            estimates[name] = fit
            persons[name] = data
            for key, v in fit.items():
                tables["prediction"].append(dict(study=name, metric=key, **v))
            for key, v in sensitivity(groups, vals).items():
                tables["sensitivity"].append(dict(study=name, metric=key, **v))
            obs = statistic(groups, vals)
            np.testing.assert_allclose(obs["evsi_weight"], fit["evsi_weight"]["mean"])
            rows = []
            for i, results in enumerate(futures):
                if i % 25 == 0:
                    print(name, "replay batch", i + 1, flush=True)
                rows.extend(results.result())
            sims = pd.DataFrame(rows)
            check(
                len(sims) == args.draws and np.isfinite(sims.values).all(),
                "Incomplete replay",
            )
            publish(args.output, sims, name + "_draws")
            for row in summarize(sims, obs):
                tables["replay"].append(dict(study=name, **row))
            rec = test.result()
            publish(args.output, rec, name + "_recovery")
            for b, r in rec.groupby("beta"):
                q = r.recovered.quantile([0.025, 0.975])
                tables["recovery"].append(
                    dict(
                        study=name,
                        beta=b,
                        n=len(r),
                        mean=r.recovered.mean(),
                        low=q.iloc[0],
                        high=q.iloc[1],
                        positive=(r.recovered > 0).mean(),
                    )
                )
    for key, a in estimates["current"].items():
        tables["comparison"].append(
            dict(metric=key, **diff(a, estimates["original"][key]))
        )
    for key in ("evsi_top", "evsi_premium", "eig_top", "quiz_bits_top", "least_top"):
        c, o = persons["current"][key], persons["original"][key]
        x = np.r_[c, o]
        g = gap(x, np.arange(len(x)) < len(c))
        tables["comparison"].append(dict(metric=key, mean=g.pop("difference"), **g))
    for key, rows in tables.items():
        publish(out, rows, key)
    print("Completed both cohorts.", flush=True)


if __name__ == "__main__":
    main()
