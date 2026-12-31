"""Use only delivered outcomes for the two studies' common behavioral measures."""

from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.io import loadmat

from behavior_intake import observe, stay_slopes
from deck_data import DISTRIBUTION
from evidence import comparisons, superiority
from feedback import check
from learning_inputs import evidence_by_run
from manuscript_stats import tsv
from surprise_bridge import history_digest

OLD = np.array([[3, 2, 1], [1, 3, 2], [2, 1, 3]]) / 6
# Three rows per letter. Ordered pairs, zero based. The old X list repeats 1 vs 3.
BANK = [(0, 2), (1, 0), (2, 1), (0, 1), (1, 2), (2, 0), (0, 2), (0, 1), (2, 0)]


def read_runs(folder, person, k):
    runs = sorted(folder.glob("*feedback_[1-4].mat"), key=lambda p: p.stem[-1])
    check([int(f.stem[-1]) for f in runs] == [1, 2, 3, 4], "Physical sequence")
    labels = ["affective", "informative"] if k == 3 else ["aff", "inf"]
    first = labels.index(runs[0].stem.split("_")[1].removesuffix("feedback"))
    for scan, f in enumerate(runs, 1):
        kind = (first + scan - 1) % 2
        check(
            f.name == f"{folder.name}_{labels[kind]}feedback_{scan}.mat", "Interleaving"
        )
        data = loadmat(f, simplify_cells=True)["data"]
        check(
            sum(t.get("noFB", 0) for t in data) == (12 if k == 3 else 0),
            "Omission count",
        )
        check(
            np.all(np.diff([t["decisionphase_onset"] for t in data]) > 0), "Scan clock"
        )
        for trial, t in enumerate(data, 1):
            deck = int(t["deckchoice"])
            missed = bool(t["lapse"])
            omission = bool(t.get("noFB", 0))
            order = t["deckorder"].tolist()
            check(
                sorted(order) == [1, 2, 3] and (deck == 0) == missed, "Response coding"
            )
            state = "miss" if missed else ("omission" if omission else "shown")
            display = str(t["choice"]) if state == "shown" else None
            p = np.nan
            if display is not None and kind:
                p = (OLD if k == 3 else DISTRIBUTION)[deck - 1, "DKXZ".index(display)]
            yield dict(
                person=person,
                study="original" if k == 3 else "current",
                scan=scan,
                trial=trial,
                run=(scan + 1) // 2,
                task="ICT" if kind else "ACT",
                state=state,
                scheduled=omission,
                deck=np.nan if missed else deck,
                side=np.nan if missed else order.index(deck) + 1,
                rt=t["RT"],
                layout="".join(map(str, order)),
                display=display,
                legacy_level=np.nan,
                programmed=p,
            )


def free_choices(data):
    check(len(data) == 30 and (data.condition == 2).sum() == 18, "Free choices")
    free = data[data.condition == 2].copy()
    check((free.deckchoice.eq(0) == free.lapse.astype(bool)).all(), "Preference lapses")
    check(
        all(
            min(p) <= 3 < max(p) and (c == 0 or c in p)
            for p, c in zip(free.trial_pair, free.deckchoice, strict=True)
        ),
        "Preference options",
    )
    pos = np.linspace(0, 1, 18)
    keep = free.deckchoice.to_numpy() > 0
    use = pos[keep]
    info = (free.deckchoice.to_numpy()[keep] > 3).astype(float)
    check((use < 0.5).any() and (use > 0.5).any(), "Insufficient free choices")
    return dict(
        preference=info.mean(),
        slope=np.polyfit(use, info, 1)[0],
        early=info[use < 0.5].mean(),
        late=info[use > 0.5].mean(),
        n_free=len(use),
    )


def original(root):
    ids = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    check(len(ids) == 33, "Use one complete publication cohort")
    rows = []
    for folder in ids:
        code = folder.name
        pref = pd.DataFrame(
            loadmat(folder / f"{code}_preference.mat", simplify_cells=True)["data"]
        )
        quiz = loadmat(folder / f"{code}_BonusGame.mat", simplify_cells=True)[
            "accuracy"
        ]
        check(len(quiz) == 9 and np.isin(quiz, [0, 1]).all(), "Quiz structure")
        rows.append(dict(person=code, quiz=quiz.mean(), **free_choices(pref)))
    d = pd.DataFrame(rows).set_index("person")
    check(
        round(d.quiz.mean() * 100, 2) == 69.36
        and round(d.preference.mean() * 100, 2) == 39.34,
        "Published aggregate mismatch",
    )
    return d


def current(previous, dynamics):
    roster = json.loads((previous / "groups.json").read_text())["screen19"]
    q = tsv(previous / "estimates/private.tsv").set_index(
        "subject", verify_integrity=True
    )
    z = tsv(dynamics / "verified/private.tsv").set_index(
        "subject", verify_integrity=True
    )
    check(
        len(roster) == 19 and set(q.index) == set(roster) == set(z.index),
        "Screened roster",
    )
    q, z = q.loc[roster], z.loc[roster]
    check(q.ict_first.equals(z.ict_first) and z.ict_first.sum() == 8, "Counterbalance")
    np.testing.assert_allclose(q.AH_U, z.AH_U)
    x = z[
        [
            "slope",
            "early",
            "late",
            "ict_first",
            "AH_U",
            "PH_U",
            "VS_U",
            "DS_U",
            "info_premium",
            "point_premium",
            "raw_slope",
        ]
    ].copy()
    x["quiz"] = q.quiz
    x["preference"] = (1 - q.wtp) / 2
    f = tsv(previous / "ordered_folds.tsv")
    check(
        len(f) == 152
        and set(f.subject) == set(roster)
        and not f.duplicated(["subject", "source", "i", "j"]).any(),
        "Frozen folds",
    )
    for task in ("ICT", "ACT"):
        mask = f.source == task
        x["train_" + task] = f[mask].groupby("subject").AH_U.mean()
        run = np.where(mask, f.i, f.j)
        for j in [1, 2]:
            block = f[run == j]
            check(
                len(block) == 76 and (block.groupby("subject").size() == 4).all(),
                "Run support",
            )
            x[task + str(j)] = block.groupby("subject").AH_U.mean()
        np.testing.assert_allclose((x[task + "1"] + x[task + "2"]) / 2, x.AH_U)
    return x


def comparison_prob(counts):
    if counts.shape[1] == 4:
        return comparisons(counts)
    totals = counts.sum(1)
    return np.array(
        [
            superiority(
                counts[i, k],
                totals[i] - counts[i, k],
                counts[j, k],
                totals[j] - counts[j, k],
            )
            for i, j in combinations(range(3), 2)
            for k in range(3)
        ]
    )


def history(d, k):
    """End-of-run observer accuracy is evidence quality, not observed learning."""
    target = OLD if k == 3 else DISTRIBUTION
    counts = np.ones((3, k), int)
    prior = comparison_prob(counts)
    keys = np.array(
        [
            target[i, t] > target[j, t]
            for i, j in combinations(range(3), 2)
            for t in range(k)
        ]
    )
    idx = (
        np.arange(12)
        if k == 4
        else np.array(
            [
                list(combinations(range(3), 2)).index(tuple(sorted(pair))) * 3 + i // 3
                for i, pair in enumerate(BANK)
            ]
        )
    )
    changes = []
    bank_changes = []
    metrics = {}
    for run in [1, 2]:
        for row in d[d.run == run].itertuples():
            a = int(row.deck) - 1
            t = "DKXZ".index(row.display)
            check(
                abs(counts[a, t] / counts[a].sum() - row.forecast) < 1e-10,
                "Forecast drift",
            )
            counts[a, t] += 1
            new = comparison_prob(counts)
            delta = abs(new - prior) * 100
            changes.append(delta.mean())
            bank_changes.append(delta[idx].mean())
            prior = new
        posterior = counts / counts.sum(1, keepdims=True)
        metrics[f"evidence{run}"] = np.mean(
            ((target - 1 / k) ** 2 - (target - posterior) ** 2).sum(1)
        )
        success = np.where(abs(prior - 0.5) < 1e-12, 0.5, (prior > 0.5) == keys)
        metrics[f"key{run}"] = success.mean()
        metrics[f"bank{run}"] = success[idx].mean()
    metrics["improvement"] = metrics["evidence2"] - metrics["evidence1"]
    if k == 4:
        for run in (1, 2):
            metrics[f"history{run}"] = history_digest(
                d[d.run == run].rename(columns={"display": "outcome"})
            )
        ref = evidence_by_run(
            d.rename(columns={"forecast": "p_prior", "display": "outcome"})
        )
        for key in ("evidence1", "evidence2", "improvement", "key1", "key2"):
            np.testing.assert_allclose(metrics[key], ref[key], atol=1e-10)
    metrics["surprise_update_r"] = np.corrcoef(d.surprise, changes)[0, 1]
    metrics["surprise_prob_r"] = np.corrcoef(d.surprise, d.programmed)[0, 1]
    return metrics, changes, bank_changes


def matched_slopes(x, nuisance, y, z, rng):
    # Keep the actual feedback history. Match transition counts, not exposure.
    index = []
    for run in [1, 2]:
        pool = np.flatnonzero(x.run.to_numpy() == run)
        check(len(pool) >= 13, "Insufficient eligible transitions")
        draws = rng.permuted(np.tile(pool, (500, 1)), axis=1)
        index.append(draws[:, :13])
    idx = np.hstack(index)
    h = nuisance[idx]
    v = z[idx]
    resid = v - (h @ (np.linalg.pinv(h, rcond=1e-10) @ v[..., None]))[..., 0]
    den = (resid**2).sum(axis=1)
    check(den.min() > 1e-9, "Degenerate matched predictor")
    return (resid * y[idx]).sum(axis=1) / den


def participant_slopes(x):
    """Standardize predictors within person/task, retaining a probability scale for stay."""
    rng = np.random.default_rng(261235)
    x = x.copy()
    x["next_layout"] = x.groupby(["person", "scan"]).layout.shift(-1)
    for (person, task), t in x[x.eligible].groupby(["person", "task"]):
        if task == "ACT":
            terms = ["points"]
        else:
            terms = ["surprise", "programmed", "update", "bank_update"]
        a = t.trial.to_numpy() / 40
        nuisance = np.column_stack(
            [
                np.ones(len(t)),
                t.run,
                a,
                a * a,
                t.exposure,
                np.log1p(t.exposure),
                t.previous_repeat.fillna(0),
                t.previous_repeat.isna(),
                pd.get_dummies(t.deck, drop_first=True),
            ]
        ).astype(float)
        same_side = [
            int(order[int(side) - 1]) == deck
            for order, side, deck in zip(t.next_layout, t.side, t.deck, strict=True)
        ]
        side_nuisance = np.column_stack(
            [nuisance, pd.get_dummies(t.side, drop_first=True), same_side, np.log(t.rt)]
        ).astype(float)
        for key in terms:
            y = t.stay.to_numpy()
            v = t[key].to_numpy()
            z = (v - v.mean()) / v.std(ddof=1)
            r = z - nuisance @ np.linalg.lstsq(nuisance, z, rcond=None)[0]
            extra = z - side_nuisance @ np.linalg.lstsq(side_nuisance, z, rcond=None)[0]
            check(r @ r > 1e-9, "No within-person support")
            matched = (
                matched_slopes(t, nuisance, y, z, rng)
                if key in ("points", "surprise")
                else None
            )
            yield dict(
                person=person,
                term=key,
                raw=z @ y / (z @ z),
                adjusted=r @ y / (r @ r),
                position=extra @ y / (extra @ extra),
                matched=matched,
                sd=v.std(ddof=1),
                n=len(t),
            )


def collect(root, b, k):
    rows = []
    for s in b.index:
        code = s.removeprefix("sub-")
        check(code.isdigit(), "Unexpected code")
        rows.extend(read_runs(root / code, s, k))
    frame = observe(pd.DataFrame(rows), k)
    order = frame[frame.scan == 1].groupby("person").task.first().eq("ICT").loc[b.index]
    if k == 4:
        check(order.equals(b.ict_first), "Physical order mismatch")
    b["ict_first"] = order
    frame["update"] = frame["bank_update"] = np.nan
    for s, d in frame[(frame.task == "ICT") & (frame.state == "shown")].groupby(
        "person"
    ):
        metrics, values, bank = history(d, k)
        frame.loc[d.index, "update"] = values
        frame.loc[d.index, "bank_update"] = bank
        for name, v in metrics.items():
            b.loc[s, name] = v
    ref = stay_slopes(frame).set_index(["person", "term"])
    estimates = pd.DataFrame(participant_slopes(frame)).set_index(["person", "term"])
    np.testing.assert_allclose(
        (estimates.adjusted / estimates.sd).loc[ref.index], ref.beta, atol=1e-9
    )
    for mode in ("raw", "adjusted", "position"):
        table = estimates[mode].unstack().add_prefix(mode + "_")
        b = b.join(table)
        b[mode + "_contrast"] = b[mode + "_points"] - b[mode + "_surprise"]
    draws = {}
    for k in ("points", "surprise"):
        draws[k] = np.stack(estimates.xs(k, level="term").loc[b.index, "matched"])
        b["matched_" + k] = draws[k].mean(1)
    delta = draws["points"] - draws["surprise"]
    b["matched_contrast"] = delta.mean(1)
    for run in (1, 2):
        one = stay_slopes(frame[frame.run == run])
        b["sensitivity" + str(run)] = (
            one[one.term == "surprise"].set_index("person").beta
        )
    b["change"] = b.late - b.early
    check(b.notna().all().all(), "Incomplete participant summaries")
    support = []
    for task, d in frame.groupby("task"):
        support.append(
            dict(
                task=task,
                total=len(d),
                misses=sum(d.state == "miss"),
                scheduled=d.scheduled.sum(),
                omission=sum(d.state == "omission"),
                shown=sum(d.state == "shown"),
                pairs=d.eligible.sum(),
                layouts=d.layout.nunique(),
            )
        )
    return b, support, delta.mean(0)
