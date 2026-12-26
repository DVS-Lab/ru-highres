"""Actual H4 templates and prospective high-minus-low repeat choices."""

from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from cohorts import groups, frame, stats
from feedback import check
from manuscript_stats import holm, tsv
from study import roots, REGS, A, ICT, KEYS, put
from simulate_rsa import unit


def weights(levels, count, rng):
    # First slice is complete, subsequent slices equalize the eight cells.
    z = np.arange(1, 5)[:, None] == levels[None, :]
    check(count > 0 and z.sum(1).min() >= count, "Missing H4 level")
    scores = rng.random((128, *z.shape))
    subset = np.where(z, scores, 2.0).argsort(-1).argsort(-1) < count
    return np.concatenate([z[None] / z.sum(1)[:, None], subset / count])


def correspondence(points, letters):
    # Both inputs in ASCENDING order. Top H4 therefore rewards inverse matching.
    a = unit(points)
    b = unit(letters)
    return ((a * (b[..., ::-1, :] - b)).sum(-1)).mean(-1)


def pattern_job(job):
    i, f = job
    rng = np.random.default_rng([261240, i])
    tables = {k: frame(f, *k) for k in KEYS}
    masks = np.load(f / "regions.npz")
    output = []
    for run in (1, 2):
        arrays = []
        z = [tables[t, run].level.to_numpy() for t in (A, ICT)]
        count = min((v == level).sum() for v in z for level in range(1, 5))
        for t, levels in zip((A, ICT), z, strict=True):
            x = np.load(f / f"{t}_{run}_24.npy", mmap_mode="r")
            arrays.append((weights(levels, count, rng), x))
        for r in REGS:
            values = correspondence(*(m @ x[:, masks[r]] for m, x in arrays))
            output.append(
                dict(
                    subject=f.name,
                    roi=r,
                    run=run,
                    full=values[0],
                    matched=values[1:].mean(),
                    count=count,
                )
            )
    return output


def choice(d):
    # The next observed trial may be separated by a missed choice.
    v = np.where(d.trial.diff(-1) == -1, d.deck == d.deck.shift(-1), np.nan)
    np.testing.assert_allclose(v, d.stay_next, equal_nan=True)
    return d.assign(stay=v).dropna(subset=["stay"])


def choice_job(job):
    _, f = job
    out = []
    for t in [A, ICT]:
        a = pd.concat([choice(frame(f, t, j)) for j in (1, 2)])
        a["high"] = a.level > 2
        rate = a.groupby("level").stay.mean()
        check(len(rate) == 4, "Missing level")
        run = a.groupby(["run", "high"]).stay.mean().unstack()
        check(run.shape == (2, 2) and run.notna().all().all(), "Missing binary group")
        raw = a.groupby("high").stay.mean()
        out.append(
            dict(
                subject=f.name,
                task=t,
                n=len(a),
                pooled=raw[True] - raw[False],
                equal=(run[True] - run[False]).mean(),
                high=raw[True],
                low=raw[False],
                **{f"level{i}": rate.loc[i] for i in range(1, 5)},
            )
        )
    return out


def h4(data):
    rows = []
    for sample, ids in groups().items():
        for spec in ["full", "matched"]:
            block = data.pivot(
                index="subject", columns=["roi", "run"], values=spec
            ).loc[ids]
            for label in ["early", "late", "change"]:
                part = []
                for roi in REGS:
                    a, b = block[roi][1], block[roi][2]
                    y = {"early": a, "late": b, "change": b - a}[label]
                    part.append(
                        dict(
                            sample=sample,
                            spec=spec,
                            roi=roi,
                            period=label,
                            **stats(y, flip=True),
                        )
                    )
                adj = holm(np.array([p["p"] for p in part[:-1]]))
                for p, v in zip(part[:-1], adj, strict=True):
                    p["holm4"] = v
                rows.extend(part)
    put("h4", rows)
    d = data[data.subject.isin(groups()["main"])].drop_duplicates(["subject", "run"])
    put(
        "matched_counts",
        d.groupby("run")["count"].agg(["min", "median", "max"]).reset_index(),
    )


def behavior(data):
    _, w, *_ = roots()
    old = tsv(w / "export/stay_margins.tsv")
    rows = []
    for sample, ids in groups().items():
        d = data[data.subject.isin(ids)]
        for k in (
            "pooled",
            "equal",
            "low",
            "high",
            "level1",
            "level2",
            "level3",
            "level4",
        ):
            v = d.pivot(index="subject", columns="task", values=k).loc[ids]
            paired = k in ("pooled", "equal")
            if sample == "main" and k.startswith("level"):
                for task, game in [(A, "points"), (ICT, "letters")]:
                    z = old[
                        (old.spec == "schedule")
                        & (old.game == game)
                        & (old.level == int(k[-1]))
                    ]
                    np.testing.assert_allclose(
                        v[task].mean(), z.equal.item(), atol=1e-8
                    )
            block = []
            for task in [A, ICT]:
                n = int(d.loc[d.task == task, "n"].sum())
                block.append(
                    dict(
                        sample=sample,
                        spec=k,
                        task=task,
                        pairs=n,
                        **stats(v[task], flip=paired),
                    )
                )
            if paired:
                for p, value in zip(
                    block, holm(np.array([r["p"] for r in block])), strict=True
                ):
                    p["holm2"] = value
                block.append(
                    dict(
                        sample=sample,
                        spec=k,
                        task="ACT-ICT",
                        pairs=d.n.sum(),
                        **stats(v[A] - v[ICT], flip=True),
                    )
                )
            else:
                for p in block:
                    for field in ["p", "t", "reference", "positive_p", "above"]:
                        p.pop(field, None)
            rows.extend(block)
    put("repeat", rows)


def main(stage):
    f, g = {"ordered": (pattern_job, h4), "choices": (choice_job, behavior)}[stage]
    o, w, *_ = roots()
    with ProcessPoolExecutor(6 if stage == "ordered" else 3) as pool:
        records = list(
            pool.map(f, enumerate(w / "cache" / s for s in groups()["complete"]))
        )
    d = pd.DataFrame(sum(records, []))
    d.to_csv(o / (stage + ".tsv"), sep="\t", index=False, mode="x")
    g(d)
    print(stage, "verified", d.subject.nunique())


if __name__ == "__main__":
    main(sys.argv[1])
