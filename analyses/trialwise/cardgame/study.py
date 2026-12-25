"""Shared conventions for restricted three-task analyses."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from feedback import check
from manuscript_stats import interval, holm, tsv
from prepare import js
from transfer import A, ICT, REGS, KEYS


def roots():
    return tuple(Path(os.environ[k]) for k in ("O", "W", "G", "H"))


def roster():
    out, w, g, h = roots()
    return js(w / "groups.json")["screen19"], js(out / "eligible.json")


def put(name, rows):
    out, *_ = roots()
    d = pd.DataFrame(rows)
    check(
        not d.empty and not set(d) & {"subject", "path", "id", "person"},
        "Export columns",
    )
    d.to_csv(out / "export" / (name + ".tsv"), sep="\t", index=False, mode="x")


def infer(x, ref=0.0):
    x = np.asarray(x, float)
    boots = np.random.default_rng(261230).choice(x, (5000, len(x))).mean(1)
    loo = (x.sum() - x) / (len(x) - 1)
    if x.std() < 1e-13:
        return dict(
            n=len(x),
            mean=x.mean(),
            low=x.mean(),
            high=x.mean(),
            reference=ref,
            above=int((x > ref).sum()),
        )
    return dict(
        **interval(x, ref),
        boot_low=np.quantile(boots, 0.025),
        boot_high=np.quantile(boots, 0.975),
        loo_min=loo.min(),
        loo_max=loo.max(),
        positive_p=ttest_1samp(x, ref, alternative="greater").pvalue,
    )


def adjust(rows, keys):
    d = pd.DataFrame(rows)
    d["adjusted"] = d.groupby(keys).p.transform(lambda a: holm(a.to_numpy()))
    return d


def reader(folder, task, i):
    return tsv(folder / f"{task}_{i}.tsv")


def check_main():
    from transfer import folds, targets_for, centered

    _, w, *_ = roots()
    groups = js(w / "groups.json")
    total = pairs = 0
    obs = []
    for s in groups["screen19"]:
        f = w / "cache" / s
        labels = {}
        for k in KEYS:
            ev = reader(f, *k)
            total += len(ev)
            pairs += sum(np.diff(ev.trial) == 1)
            labels[k] = targets_for(ev, k[0])[0]
        grid = np.load(f / "regions.npz")
        vals = []
        for roi in ("ventral", "anterior"):
            x = {
                k: centered(np.load(f / f"{k[0]}_{k[1]}_24.npy")[:, grid[roi]])[None]
                for k in KEYS
            }
            p, u = folds(x, labels)[0].mean(0)[:2]
            vals.append(p - u)
        obs.append(vals[0] - vals[1])
    ref = js(Path(os.environ["REFERENCE"]))
    check(
        [len(obs) * 160, total, pairs] == ref["census"], "Prior trial counts"
    )
    check(
        sum(np.array(obs) > 0) == ref["positive"]
        and abs(np.mean(obs) - ref["contrast"]) < 0.0001,
        "Baseline",
    )
    print(
        "Prior census and transfer reproduced", total, pairs, np.mean(obs), flush=True
    )
    return pd.Series(obs, index=groups["screen19"])


__all__ = [
    "REGS",
    "KEYS",
    "ICT",
    "A",
    "put",
    "infer",
    "adjust",
    "roots",
    "roster",
    "reader",
    "check_main",
]
