"""Training dependence and order checks for the frozen observer comparison."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.io import loadmat
from cohorts import groups
from study import roots
from choice_models import dataset
from learning import forecast, retention
from summaries import save
from manuscript_stats import tsv
from money_audit import reconstruct


def refit(args):
    drop, x, y, cue, who, run = args
    lps = []
    for j in range(19):
        if j == drop:
            continue
        test = who == j
        train = ~test & (who != drop)
        p, post, _, _ = forecast(x, cue, y, who, train, test)
        _, _, _, _, v, _ = retention(x, cue, y, train, who)
        second = run[test] == 1
        locked = np.einsum("i,nij->nj", post[(~second).sum()], v[test][second])
        scores = np.log(p[np.arange(test.sum()), :, y[test]])
        fixed = np.log(locked[np.arange(second.sum()), y[test][second]])
        frozen = scores[second].mean(0)
        frozen[-1] = fixed.mean()
        lps.append([scores.mean(0), scores[second].mean(0), frozen])
    return np.stack(lps)


def log_check(ids):
    o, w, g, h = roots()
    rec = Path(os.environ["REC"])
    gap = Path(os.environ["GAP"])
    raw = Path(os.environ["BEHAV"])
    records = []
    positions = []
    for s in ids:
        base = (
            g
            if s in groups()["paired"]
            else rec
            if (rec / "labels" / f"{s}_1.tsv").exists()
            else gap
        )
        for i in [1] if base == rec else [1, 2]:
            p = raw / s[4:] / f"{s[4:]}_GuessingGame{i}.mat"
            d = pd.DataFrame(loadmat(p, simplify_cells=True)["data"])
            positions.append(d.outcome.to_numpy())
            hit = d[d.lapse == 0]
            np.testing.assert_array_equal(
                reconstruct(hit.ishigh, hit.cardvalue), hit.outcome
            )
            present = 0
            for k, label in enumerate(["loss", "neutral", "gain"], 1):
                ev = (
                    raw / "EV_files_GuessingGame" / s[4:] / f"run{i}" / (label + ".txt")
                )
                if ev.exists():
                    np.testing.assert_allclose(
                        np.loadtxt(ev, ndmin=2)[:, 0],
                        hit.loc[hit.outcome == k, "feedback_onset"],
                        atol=0.0001,
                        rtol=0,
                    )
                    present += 1
            clocks = tsv(gap / "clocks.tsv")
            scan = clocks[(clocks.subject == s) & (clocks.scan == 4 + i)]
            assert len(scan) == 1 and scan.task.item() == "card"
            records.append(
                dict(
                    run=i,
                    count=len(hit),
                    ev_files=present,
                    clock=scan.dt.item(),
                    frames=scan.observed.item(),
                )
            )
    assert len(records) == 37 and np.unique(positions, axis=0).shape[0] == 1
    save(
        "clock_check",
        pd.DataFrame(records)
        .groupby("run")
        .agg(
            windows=("count", "size"),
            hits=("count", "sum"),
            ev_files=("ev_files", "sum"),
            min_dt=("clock", "min"),
            max_dt=("clock", "max"),
            frames=("frames", "sum"),
        )
        .reset_index(),
    )


def main():
    ids = groups()["main"]
    log_check(ids)
    x, y, _, _, run, times, who, v = dataset(ids)
    cue = v[..., 0] * 50
    with ProcessPoolExecutor(8) as pool:
        full, *refits = pool.map(
            refit, [(i, x, y, cue, who, run) for i in range(-1, 19)]
        )
    save("score_jackknife", summarize(full, np.stack([r.mean(0) for r in refits])))


def summarize(full, reduced):
    rows = []
    for j, name in enumerate(["both", "second", "second_locked"]):
        for a in (1, 2, 3):
            for b in range(a):
                v = (full[:, j, a] - full[:, j, b]).mean()
                loo = reduced[:, j, a] - reduced[:, j, b]
                se = loo.std() * np.sqrt(18)
                width = se * t.ppf(0.975, 18)
                rows.append(
                    dict(
                        period=name,
                        term=f"M{a}-M{b}",
                        n=19,
                        mean=v,
                        low=v - width,
                        high=v + width,
                        sem=se,
                        t=v / se,
                        p=t.sf(abs(v / se), 18) * 2,
                    )
                )
    return rows


if __name__ == "__main__":
    main()
