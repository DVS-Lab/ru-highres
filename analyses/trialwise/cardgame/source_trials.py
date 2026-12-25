"""Sensitivity checks on a fixed source-run contrast, retaining prior target folds."""

from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np
import pandas as pd
from decode_card import projection, correlation, ridge
from guessing_transfer import training_target
from feedback import check
from transfer import centered
from prepare import js, digest
from manuscript_stats import tsv
from study import put, infer, KEYS
from source_order import setup, changes, order_for


def schedule(ids, g):
    d = pd.concat([tsv(g / "labels" / f"{s}_{i}.tsv") for s in ids for i in [1, 2]])
    z = d.groupby("trial").outcome
    check(len(z) == 45 and z.nunique().eq(1).all(), "Not a shared schedule")
    return z.first().sort_index().to_numpy()


def load(s):
    o, prev, _, w, g, _ = setup()
    cache = w / "cache" / s
    base = prev / "people" / s
    grid = np.load(cache / "regions.npz")
    hashes = js(base / "checksums.json")
    trials = tsv(prev / "trials.tsv")
    events = trials[trials.subject == s]
    coverage = tsv(prev / "coverage.tsv")
    card = []
    quality = []
    shared = None
    for i in (1, 2):
        path = g / "film24" / s / f"card_{i}.feat/trials.tsv"
        check(digest(path) == hashes[str(path)], "Source label file changed")
        d = tsv(path)
        with np.load(base / f"card_{i}.npz") as raw:
            if shared is not None:
                np.testing.assert_array_equal(shared, raw["shared"])
            shared = raw["shared"]
            x = raw["maps"][:, grid["ventral"][shared]].astype(float)
            time = np.arange(272) * 2 + float(raw["start"])
        np.testing.assert_array_equal(d.pe, 1 + np.arange(len(d)))
        check(len(x) == len(d) and np.isfinite(x).all(), "Nonfinite input")
        motion = tsv(
            g
            / "jobs"
            / s
            / "derivatives"
            / s
            / "func"
            / f"{s}_task-card_run-{i:02}_desc-confounds_timeseries.tsv"
        )
        fd = motion.framewise_displacement.to_numpy().copy()
        fd[0] = 0
        dv = motion.std_dvars.to_numpy()
        intervals = [(time >= t) & (time < t + 8) for t in d.onset]
        np.testing.assert_allclose(d.fd, [fd[j].mean() for j in intervals], atol=1e-6)
        d["peak"] = [fd[j].max() for j in intervals]
        d["dv"] = [dv[j].mean() for j in intervals]
        d["amp"] = x.mean(1)
        cov = coverage.query("subject==@s and run==@i and roi=='ventral'").iloc[0]
        np.testing.assert_allclose(fd.mean(), cov.fd)
        check(x.shape[1] == cov.n and np.isfinite(d.dv).all(), "Coverage or motion")
        card.append((d, centered(x)))
        quality.append(
            dict(
                fd=fd.mean(), high=(fd > 0.5).sum(), dvars=dv[1:].mean(), tsnr=cov.tsnr
            )
        )
    targets = []
    for task, i in KEYS:
        d = events[(events.task == task) & (events.run == i)].reset_index(drop=True)
        np.testing.assert_array_equal(d.trial, tsv(cache / f"{task}_{i}.tsv").trial)
        x = np.load(cache / f"{task}_{i}_24.npy")[:, grid["ventral"] & shared].astype(
            float
        )
        targets.append((task, d, centered(x)))
    return card, quality, targets, order_for(events)


def projection_set(targets, clean=False):
    out = []
    for task, d, x in targets:
        ok = d.fd <= 0.5 if clean else np.ones(len(d), bool)
        _, y, p = projection(d.loc[ok].reset_index(drop=True), task)
        out.append((p, x[ok], y[:, 0]))
    return out


def train(d, x, adjust=False):
    y, p = training_target(d)
    check(d.outcome.isin([1, 3]).all() and d.outcome.nunique() == 2, "Signed classes")
    if adjust:
        # Remove the full behavioral and motion space from both sides.
        a = p @ d[["fd", "peak", "dv"]].to_numpy()
        q = p - a @ np.linalg.pinv(a, rcond=1e-10)
        y = q @ y
        check(np.linalg.norm(y) > 1e-6, "Collinear source")
        y /= np.linalg.norm(y)
        x = q @ x
    return ridge(x, y.ravel())


def transfer(beta, targets):
    r = np.array([correlation(p, x @ beta, y) for p, x, y in targets])
    return r.reshape(2, 2).mean(1)


def paired_slots(card, censor=False):
    a, b = [d[d.outcome != 2] for d, x in card]
    both = a.merge(b, on="trial", validate="one_to_one")
    check(both.outcome_x.eq(both.outcome_y).all(), "Schedule conflict")
    if censor:
        both = both[(both.peak_x <= 0.5) & (both.peak_y <= 0.5)]
    return both.trial.values


def evaluate(card, targets, method):
    vals = []
    weights = []
    n = []
    for d, x in card:
        keep = d.outcome != 2
        if method in ("clean", "clean_both"):
            keep &= d.peak <= 0.5
        if method in ("matched", "matched_clean", "matched_early", "matched_late"):
            keep &= d.trial.isin(paired_slots(card, method == "matched_clean"))
        if method in ("early", "matched_early"):
            keep &= d.trial <= 22
        if method in ("late", "matched_late"):
            keep &= d.trial > 22
        if method == "behavior":
            y, p = training_target(d[keep])
            beta = ridge(p @ x[keep], y.ravel())
        elif method == "fixed_labels":
            y = d.loc[keep, "outcome"].values - 2
            beta = ridge(x[keep], y)
        else:
            beta = train(d[keep], x[keep], method == "partial")
        vals.append(transfer(beta, targets))
        n.append(int(keep.sum()))
        weights.append(beta)
    return np.array(vals), min(n), np.corrcoef(weights)[0, 1]


def run(args):
    s, mode = args
    o, prev, gap, w, g, ids = setup()
    card, quality, targets, order = load(s)
    proj = projection_set(targets)
    clean = projection_set(targets, True)
    ref = (
        tsv(gap / "order_scores.tsv")
        .query("subject==@s and roi=='ventral' and estimator=='film'")
        .sort_values("run")
    )
    methods = (
        [
            "base",
            "clean",
            "clean_target",
            "clean_both",
            "matched",
            "matched_clean",
            "partial",
            "fixed_labels",
        ]
        if mode == "motion"
        else ["base", "early", "late", "matched_early", "matched_late"]
    )
    rows = []
    for method in methods:
        test = clean if method in ("clean_target", "clean_both") else proj
        z, n, alignment = evaluate(card, test, method)
        if method == "base":
            np.testing.assert_allclose(z, ref[["act", "ict"]].values, atol=1e-7)
        vals = changes(z)
        rows.append(
            dict(
                subject=s,
                method=method,
                order=order,
                minimum=n,
                alignment=alignment,
                first=z[0, 0] - z[0, 1],
                second=z[1, 0] - z[1, 1],
                **vals,
            )
        )
    checks = []
    for i, ((d, x), q) in enumerate(zip(card, quality), 1):
        for part, v in [
            ("all", d),
            ("early", d[d.trial <= 22]),
            ("late", d[d.trial > 22]),
        ]:
            grp = v.groupby("outcome")
            means = grp.amp.mean()
            data = dict(
                gain=means[3],
                loss=means[1],
                neutral=means[2],
                signed=means[3] - means[1],
                unsigned=0.5 * (means[3] + means[1]) - means[2],
                average=v.amp.mean(),
                rt=v.RT.mean(),
                missed={"all": 45, "early": 22, "late": 23}[part] - len(v),
                fd_balance=grp.fd.mean()[3] - grp.fd.mean()[1],
                dv_balance=grp.dv.mean()[3] - grp.dv.mean()[1],
                trial_fd=v.fd.mean(),
            )
            if part == "all":
                data.update(q)
            checks.append(dict(subject=s, run=i, part=part, **data))
    return rows, checks


def behavior_only(s):
    card, _, targets, _ = load(s)
    v, _, _ = evaluate(card, projection_set(targets), "behavior")
    return changes(v)


def compare_motion(ids, o):
    # Both-sided behavioral residualization is the proper comparator for
    # adding FD, peak FD and DVARS to both the maps and training target.
    with ProcessPoolExecutor(5) as pool:
        baseline = pd.DataFrame(list(pool.map(behavior_only, ids)), index=ids)
    scores = tsv(o / "motion_scores.tsv")
    partial = scores.query("method=='partial'").set_index("subject").loc[ids]
    out = []
    for k in ("act", "ict", "contrast"):
        for tag, v in [
            ("behavior", baseline[k]),
            ("extra_motion", partial[k] - baseline[k]),
        ]:
            out.append(dict(method=tag, metric=k, **infer(v)))
    put("isolated_motion", out)


def main():
    o, prev, _, _, g, ids = setup()
    mode = sys.argv[1]
    check(mode in ("motion", "time", "isolate"), "Select diagnostic")
    schedule(ids, g)
    if mode == "isolate":
        compare_motion(ids, o)
        return
    with ProcessPoolExecutor(5) as pool:
        a, b = zip(*pool.map(run, [(s, mode) for s in ids]))
    z = pd.DataFrame(sum(a, []))
    z.to_csv(o / f"{mode}_scores.tsv", sep="\t", index=False)
    if mode == "time":
        pd.DataFrame(sum(b, [])).to_csv(o / "quality.tsv", sep="\t", index=False)
    rows = []
    keys = ("act", "ict", "contrast", "alignment", "first", "second")
    for method, q in z.groupby("method"):
        for metric in keys:
            for key, t in [
                ("all", q),
                ("ACT_first", q[q.order == 1]),
                ("ICT_first", q[q.order == 0]),
            ]:
                rows.append(
                    dict(
                        method=method,
                        group=key,
                        metric=metric,
                        min_train=t.minimum.min(),
                        **infer(t[metric]),
                    )
                )
    put(mode, rows)
    print("Verified both sources", len(ids), mode)


if __name__ == "__main__":
    main()
