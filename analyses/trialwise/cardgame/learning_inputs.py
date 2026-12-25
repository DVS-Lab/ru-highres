"""Independent evidence, choice, and neural summaries for the order check."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from bonus_value import bonus_values
from deck_data import DISTRIBUTION
from deck_learning import held_out
from deck_replay import person as replay
from evidence import bonus_accuracy
from feedback import annotate, check
from main_context import original, assemble, read_scores, mean_person
from main_leverage import supported
from manuscript_stats import tsv
from study import infer, put
from transfer import ICT, KEYS, targets_for, centered, folds

DRAWS = 2000


def evidence_by_run(d):
    """Reduction in squared error from a uniform forecast; equal deck weight."""
    counts = np.ones((3, 4), int)
    data = {}
    for j in (1, 2):
        f = d[d.run == j]
        check(
            len(f) and f.trial.is_monotonic_increasing and f.trial.is_unique,
            "Incorrect scheduled order",
        )
        for r in f.itertuples():
            a = counts[int(r.deck) - 1]
            k = "DKXZ".index(r.outcome)
            check(
                a.sum() - 4 == r.exposure and np.isclose(a[k] / a.sum(), r.p_prior),
                "Mismatched prior",
            )
            a[k] += 1
        p = counts / counts.sum(1, keepdims=True)
        data[f"evidence{j}"] = (
            ((DISTRIBUTION - 0.25) ** 2 - (DISTRIBUTION - p) ** 2).sum(1)
        ).mean()
        data[f"key{j}"] = bonus_accuracy(d[d.run <= j])
        data[f"skill{j}"] = np.log2(f.p_prior / 0.25).mean()
        data[f"balance{j}"] = -np.std((counts.sum(1) - 4) / (counts.sum() - 12))
    data["improvement"] = data["evidence2"] - data["evidence1"]
    return data


def evidence(job):
    folder, i = job
    d = pd.concat([tsv(folder / f"{ICT}_{j}.tsv") for j in (1, 2)], ignore_index=True)
    scores = evidence_by_run(d)
    # Match the original 500 schedules exactly, extending them for person scores.
    m = replay((folder, i, DRAWS))["metrics"]
    for j, col in enumerate(["all", "1", "2"]):
        scores[f"sampling{col}"] = m[0, j] - m[1:, j].mean()
        scores[f"raw{col}"] = m[0, j]
    return scores, m


def choices(jobs, people, out):
    # Only the observed histories. The nested baseline includes position,
    # repeats, exposure and recency but no letter history.
    samples = [replay((folder, i, 0)) for folder, i in jobs]
    x = [(np.concatenate([v["base"], v["extra"][0]], axis=2), v["y"]) for v in samples]
    k = x[0][0].shape[-1]
    rows = []
    for i, scores in held_out(x, -1, (k - 3, k - 1, k)):
        a, b, c = [s[0] for s in scores]
        n = len(tsv(jobs[i][0] / f"{ICT}_1.tsv"))
        rows.append(
            dict(
                subject=people[i],
                letter1=(c - a)[:n].mean(),
                letter2=(c - a)[n:].mean(),
                letter_all=(c - a).mean(),
                evsi_gain=(c - b).mean(),
            )
        )
    df = pd.DataFrame(rows).set_index("subject").loc[people]
    ref = tsv(Path(os.environ["DECK"]) / "export/strategy.tsv")
    np.testing.assert_allclose(
        df.evsi_gain.mean(),
        ref.query("spec=='rich' and task=='ICT' and period=='overall'")["mean"].item(),
        atol=1e-6,
    )
    df.to_csv(out / "choice.tsv", sep="\t", mode="x", index_label="subject")


def restart(d):
    rows = annotate([d.to_dict("records")], ICT)
    rows["shift_pp"] = bonus_values(rows).shift_pp
    return rows


def neural(folder):
    with np.load(folder / "regions.npz") as masks:
        x = {r: {} for r in ("ventral", "anterior")}
        labs = {}
        for t, j in KEYS:
            d = tsv(folder / f"{t}_{j}.tsv")
            maps = np.load(folder / f"{t}_{j}_24.npy", mmap_mode="r")
            check(len(d) == len(maps), "Input alignment")
            for r in x:
                x[r][t, j] = centered(maps[:, masks[r]])[None]
            labs[t, j] = targets_for(d, t)[0]
            if t == ICT:
                fresh = targets_for(restart(d), t)[0]
                if j == 1:
                    np.testing.assert_allclose(fresh[0], labs[t, j][0], atol=1e-8)
                labs[t, j] = fresh
    records = []
    for r in x:
        for (src, i, j), v in zip(
            product(("ACT", "ICT"), (1, 2), (1, 2)), folds(x[r], labs)[0], strict=True
        ):
            records.append(
                dict(subject=folder.name, roi=r, source=src, i=i, j=j, P=v[0], U=v[1])
            )
    return records


def summaries(w, order, folders, out):
    prev = Path(os.environ["CONTEXT"])
    q = read_scores(w, order)
    keys = ["subject", "source", "i", "j"]
    cols = ["VS_P", "VS_U", "AH_P", "AH_U"]

    def sorted_scores(df):
        return df.set_index(keys).sort_index()[cols]

    np.testing.assert_allclose(
        sorted_scores(q), sorted_scores(tsv(prev / "ordered_folds.tsv")), atol=1e-8
    )
    with ProcessPoolExecutor(6) as pool:
        reset = assemble(pd.DataFrame(sum(pool.map(neural, folders), [])), order)

    def by_run(d, task):
        return np.where(d.source == task, d.i, d.j)

    def avg(d):
        return mean_person(d, order)

    def select(d, t, j):
        return d[by_run(d, t) == j]

    np.testing.assert_allclose(
        sorted_scores(select(reset, "ICT", 1)),
        sorted_scores(select(q, "ICT", 1)),
        atol=1e-8,
    )
    results = {
        "original": avg(q),
        "support": avg(supported(q, tsv(prev / "support.tsv"))),
    }
    for task in ["ICT", "ACT"]:
        for j in [1, 2]:
            results[f"{task}{j}"] = avg(select(q, task, j))
        results[f"{task}_change"] = results[task + "2"] - results[task + "1"]
        results[task + "_train"] = avg(q[q.source == task])
    for name, z in [("carry", q), ("reset", reset)]:
        second = select(z, "ICT", 2)
        results[name + "_22"] = avg(select(second, "ACT", 2))
        if name == "reset":
            results["reset_ICT2"] = avg(second)
    extra = tsv(prev / "targets_folds.tsv")
    base = extra[extra.method == "base"]
    for tag in ["net", "strict"]:
        results[tag] = avg(
            assemble(base.assign(P=base["P_" + tag], U=base["U_" + tag]), order)
        )
    results["lowfd"] = avg(assemble(extra[extra.method == "lowfd"], order))
    results["motion6"] = avg(read_scores(w, order, 6))
    pd.concat(results, names=["spec", "subject"]).to_csv(
        out / "neural.tsv", sep="\t", mode="x"
    )


def main(mode):
    w, _, order = original()
    people = order.index
    check(len(people) == 19 and order.sum() == 11, "Order audit")
    out = Path(os.environ["O"])
    folders = [w / "cache" / s for s in people]
    jobs = [(f, i) for i, f in enumerate(folders)]
    if mode == "neural":
        summaries(w, order, folders, out)
    elif mode == "choice":
        choices(jobs, people, out)
    elif mode == "evidence":
        with ProcessPoolExecutor(6) as pool:
            scores, m = zip(*pool.map(evidence, jobs), strict=True)
        ref = np.load(Path(os.environ["DECK"]) / "schedule_draws.npy")
        m = np.stack(m)
        np.testing.assert_allclose(m.mean(0)[: len(ref)], ref[:, :5], atol=1e-8)
        df = pd.DataFrame(scores, index=people)
        df.index.name = "subject"
        df.to_csv(out / "evidence.tsv", sep="\t", mode="x")
        np.save(out / "samples.npy", m[:, :, :3])
        rows = []
        for j, label in enumerate(["all", "1", "2"]):
            v = m[:, :, j].mean(0)
            z = v[1:] - v[1:].mean()
            val = df["sampling" + label].to_numpy()
            rows.append(
                dict(
                    period=label,
                    observed=v[0],
                    null=v[1:].mean(),
                    draws=len(z),
                    replay_p=(1 + (abs(z) >= abs(val.mean())).sum()) / len(v),
                    **infer(val),
                )
            )
        put("schedule", rows)
    else:
        raise ValueError(mode)
    print(mode, "validated", len(people), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
