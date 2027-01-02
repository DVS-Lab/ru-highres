"""Matched, uncentered monetary reference; extend Shen_neutral using verified caches."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import t

from cohorts import groups, frame
from feedback import check
from guess_film import events
from recover_single import build_events
from manuscript_stats import tsv
from pilot import responses
from prepare import js
from recovery import fixed_gls
from regional_slopes import controls, indicators
from glm_card import centered, zscore, fit
from study import A, ICT, roots
from summaries import estimate, holm, save

ROI = ("ventral", "dorsal")
NAMES = ("ACT", "ICT", "loss", "neutral", "gain")


def card(s, i, base, broken):
    job = base / "jobs" / s
    stem = f"{s}_task-card_run-{i:02}"
    raw = pd.DataFrame(
        loadmat(
            Path(os.environ["BEHAV"]) / s[4:] / f"{s[4:]}_GuessingGame{i}.mat",
            simplify_cells=True,
        )["data"]
    )
    ev = (
        build_events(raw)
        if broken
        else tsv(job / "pilot/input" / s / "func" / f"{stem}_events.tsv")
    )
    trial = events(raw, ev, i)
    label = tsv(job / f"labels{i}.tsv" if broken else base / "labels" / f"{s}_{i}.tsv")
    cols = [
        "trial",
        "choice_onset",
        "choice_duration",
        "onset",
        "duration",
        "outcome",
        "ishigh",
        "RT",
    ]
    np.testing.assert_allclose(
        trial[cols].astype(float),
        label[cols].astype(float),
        atol=0.00011,
        rtol=0,
        equal_nan=True,
    )
    hit = raw.lapse.eq(0)
    y = trial.outcome.dropna().values
    np.testing.assert_array_equal(y == 2, raw.cardvalue[hit].values == 5)
    check(set(y) == {1, 2, 3} and len(trial) == 45, "Codes")
    gap = Path(os.environ["GAP"])
    prefix = "replay" if broken else "full"
    ix = (
        np.array(js(job / "spatial-only.json")["indices"][i - 1])
        if broken
        else np.arange(272)
    )
    check(np.all(np.diff(ix) > 0) and ix[-1] < 272, "Gap index")
    variants = []
    ok = None
    for key, clock in (
        ("estimates", "nominal"),
        ("restricted", "nominal"),
        ("estimates", "stamp"),
    ):
        with np.load(gap / key / s / f"{prefix}_{clock}{i}.npz") as d:
            valid = d["ok"]
            maps = d["maps"].astype(float)
        check(
            maps.shape == (len(y), len(valid)) and np.isfinite(maps[:, valid]).all(),
            "Card grid",
        )
        if ok is not None:
            np.testing.assert_array_equal(ok, valid)
        ok = valid
        variants.append(np.stack([maps[y == k].mean(0) for k in (1, 2, 3)]))
    return (
        ok,
        variants,
        [(y == k).sum() for k in (1, 2, 3)],
        raw.outcome.values,
        len(ix),
    )


def person(s):
    _, w, g, _ = roots()
    gap, rec = [Path(os.environ[k]) for k in ("GAP", "REC")]
    base = (
        g
        if s in groups()["paired"]
        else rec
        if (rec / "labels" / f"{s}_1.tsv").exists()
        else gap
    )
    games = [card(s, i, base, base == gap) for i in ([1] if base == rec else [1, 2])]
    shared = np.logical_and.reduce([r[0] for r in games])
    f = w / "cache" / s
    grid = np.load(f / "regions.npz")
    masks = [grid[k] & shared for k in ROI]
    check(min(m.sum() for m in masks) > 20, "Insufficient overlap")
    support = [m.sum() / grid[k].sum() for m, k in zip(masks, ROI)]
    money = (
        np.array([[[v[:, m].mean(1) for m in masks] for v in z[1]] for z in games])
        .mean(0)
        .transpose(0, 2, 1)
    )
    meta = {r["key"]: r for r in js(f / "done.json")}
    counts = [0, 0]
    means = []
    for j, task in enumerate((A, ICT)):
        runs = []
        for i in (1, 2):
            key = f"{task}_{i}"
            d = frame(f, task, i)
            n = len(d)
            counts[j] += n
            check(np.allclose(d.duration, 1) and n <= 40, "Duration")
            with np.load(f / (key + "_fit.npz")) as src:
                x, y = src["x"].astype(float), src["y"].astype(float)
            check(y.shape == (326, len(shared)) and np.isfinite(y).all(), "Main grid")
            times = np.arange(len(x)) * 2 + meta[key]["start"]
            np.testing.assert_allclose(
                x[:, :n], centered(responses(times, d.onset, d.duration)), atol=1e-6
            )
            averages = np.stack([y[:, m].mean(1) for m in masks], axis=1)
            vals = []
            for dur in (1, 0.75):
                design = x.copy()
                if dur != 1:
                    design[:, :n] = centered(responses(times, d.onset, np.full(n, dur)))
                check(
                    np.linalg.matrix_rank(np.c_[design, np.ones(len(design))])
                    == design.shape[1] + 1,
                    "Rank",
                )
                op = fixed_gls(design, y)[0][:n]
                vals.append(op.mean(0) @ averages)
            a = responses(times, d.choice_onset, d.choice_duration)
            nu = np.c_[x[:, n:], zscore(a @ indicators(d.deck))]
            full = np.c_[x[:, :n].sum(1), nu, x[:, :n] @ controls(d, task)]
            vals.append(np.array([fit(full, v)[0][0] for v in averages.T]))
            runs.append(vals)
        means.append(np.mean(runs, axis=0))
    q = np.stack(means, axis=1)
    out = np.stack(
        [
            np.vstack([q[a], money[b]])
            for a, b in ((0, 0), (1, 0), (0, 1), (0, 2), (2, 0))
        ]
    )
    return (
        out,
        [*counts, len(games), *np.sum([r[2] for r in games], axis=0)],
        support,
        [r[3] for r in games],
        [r[4] for r in games],
    )


def compare(y, method):
    check(y.shape == (19, 5, 2) and np.isfinite(y).all(), "Incomplete cells")
    delta = y[:, :2] - y[:, 3:4]
    np.testing.assert_allclose(delta[:, 0] - delta[:, 1], y[:, 0] - y[:, 1], atol=1e-10)
    contrasts = []
    conjunction = []
    for j, r in enumerate(["VS", "DS"]):
        stats = []
        for name, v in [
            *zip(NAMES, y[:, :, j].T),
            ("ACT-ICT", y[:, 0, j] - y[:, 1, j]),
            ("gain-loss", y[:, 4, j] - y[:, 2, j]),
            ("ACT-neutral", delta[:, 0, j]),
            ("ICT-neutral", delta[:, 1, j]),
        ]:
            est = estimate(v, flip=True)
            if name.endswith("-neutral"):
                stats.append(t.sf(est["t"], 18))
            contrasts.append(dict(method=method, roi=r, term=name, **est))
        conjunction.append(dict(method=method, roi=r, p_both=max(stats)))
    for row, v in zip(conjunction, holm([r["p_both"] for r in conjunction])):
        row["either_roi"] = v
    return contrasts, conjunction


def main():
    clock = tsv(Path(os.environ["REC"]) / "clock.tsv")
    check(
        len(clock) == 37 and clock.assigned.all() and clock.residual.abs().max() < 2,
        "Clock",
    )
    ids = groups()["main"]
    with ProcessPoolExecutor(5) as pool:
        y, count, supp, seq, obs = zip(*pool.map(person, ids))
    counts = np.sum(count, axis=0)
    _, w, _, _ = roots()
    sessions = tsv(w / "audit.tsv").query("subject in @ids")
    np.testing.assert_array_equal(
        counts[:2], sessions.groupby("task").n.sum().loc[[A, ICT]]
    )
    totals = tsv(Path(os.environ["O"]) / "export/clock_check.tsv")
    check(
        counts[2] == len(clock) == totals.windows.sum()
        and counts[3:].sum() == totals.hits.sum(),
        "Roster",
    )
    print("counts", counts, "frames", sorted(set(sum(obs, []))), flush=True)
    qa = dict(zip(["ACT", "ICT", "windows", "loss", "neutral", "gain"], counts))
    for j, r in enumerate(["VS", "DS"]):
        qa[r + "_min"] = np.min(supp, axis=0)[j]
        qa[r + "_mean"] = np.mean(supp, axis=0)[j]
        qa[f"schedules{j + 1}"] = len(set(tuple(z[j]) for z in seq if len(z) > j))
    qa["clock_max_error"] = clock.residual.abs().max()
    qa["frames"] = sum(sum(obs, []))
    save("money_qc", [qa])
    result = []
    both = []
    for mat, name in zip(
        np.stack(y).transpose(1, 0, 2, 3),
        ["actual", "common075", "money_reml", "money_stamp", "main_adjusted"],
    ):
        a, b = compare(mat, name)
        result.extend(a)
        both.extend(b)
    save("reference", result)
    save("conjunction", both)
    np.save(Path(os.environ["O"]) / "reference.npy", np.stack(y))


if __name__ == "__main__":
    main()
