"""Cross-run signed-outcome validation and fixed-axis transfer."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from feedback import check
from guessing_transfer import training_target
from manuscript_stats import tsv, holm
from searchlight import label_set
from transfer import centered, targets_for, folds
from study import A, KEYS, REGS, roots, roster, infer, put, check_main


def ridge(x, y):
    z = x - x.mean(0)
    sd = z.std(0)
    sd[sd < 1e-10] = 1
    z = z / sd
    return (z.T @ np.linalg.solve(z @ z.T + x.shape[1] * np.eye(len(z)), y)).T / sd


def auc(y, s):
    a = s[y == 3]
    b = s[y == 1]
    return (a[:, None] > b).mean((0, 1)) + 0.5 * (a[:, None] == b).mean((0, 1))


def both(x):
    return x - x.mean(axis=0)


def fold(train, test, r, z, nuis=False, exclude=False):
    """No fitting on test features, outcomes or nuisance variables."""
    score = np.empty(len(test))
    codes = np.floor((z.trial.values - 1) / 9) if exclude else np.zeros(len(test))
    for k in np.unique(codes):
        a = ((r.trial.values - 1) // 9 != k) if exclude else np.ones(len(r), bool)
        y = r.outcome.values[a] - 2 if nuis else training_target(r.loc[a])[0].ravel()
        b = ridge(train[a], y)
        score[codes == k] = (test[codes == k] - train[a].mean(0)) @ b
    return score


def rotate(train, test, r, z, shifts):
    # All offsets permute the row order only; centering and scale are invariant.
    y = training_target(r)[0].ravel()
    bank = np.column_stack([np.roll(y, -i) for i in range(len(y))])
    scores = test @ ridge(train, bank).T
    u, v = shifts
    rows = (np.arange(len(test))[:, None] - v) % len(test)
    return auc(z.outcome.values, scores[rows, u])


def features(x, kind, ev):
    if kind == "nuisance":
        return np.column_stack(
            [
                ev.RT,
                ev.ishigh,
                ev.fd,
                ev.trial,
                ev.trial**2,
                ev.onset - ev.choice_onset,
                ev.onset,
            ]
        )
    if kind == "mean":
        return x.mean(1, keepdims=True)
    return centered(x)


def projection(ev, task):
    names = (
        ["points"]
        if task == A
        else ["shift_pp", "surprise_bits", "programmed", "p_prior"]
    )
    y, p, _ = label_set(ev, task, names)
    return names, y, p[0]


def correlation(p, x, y):
    z = p @ x
    return z @ y / np.linalg.norm(z)


def person(arg):
    j, s = arg
    o, w, g, h = roots()
    out = o / "people" / s
    f = w / "cache" / s
    grid = np.load(f / "regions.npz")
    rng = np.random.default_rng(261230 + j)
    card = []
    shared = None
    for i in (1, 2):
        d = tsv(g / "film24" / s / f"card_{i}.feat/trials.tsv")
        a = d.outcome.isin([1, 3])
        with np.load(out / f"card_{i}.npz") as ar:
            m = ar["shared"]
            if shared is not None:
                np.testing.assert_array_equal(m, shared)
            shared = m
            card.append((d[a].reset_index(drop=True), ar["maps"][a]))
    offsets = [rng.integers(len(r), size=2000) for r, _ in card]
    table = tsv(o / "trials.tsv")
    data = {
        (t, i): table[
            (table.subject == s) & (table.task == t) & (table.run == i)
        ].reset_index(drop=True)
        for t, i in KEYS
    }
    for (t, i), ev in data.items():
        np.testing.assert_array_equal(ev.trial, tsv(f / f"{t}_{i}.tsv").trial)
    test = {(t, i): np.load(f / f"{t}_{i}_24.npy")[:, shared] for t, i in KEYS}
    lab = {k: targets_for(d, k[0])[0] for k, d in data.items()}
    dest = {k: projection(d, k[0]) for k, d in data.items()}
    n = min(map(len, data.values()))
    draws = {
        k: [np.sort(rng.choice(len(d), n, replace=False)) for a in range(128)]
        for k, d in data.items()
    }
    records = []
    validation = []
    effects = []
    null = []
    for roi in REGS:
        mask = grid[roi][shared]
        mats = {k: x[:, mask] for k, x in test.items()}
        v = folds({k: centered(x)[None] for k, x in mats.items()}, lab)[0].mean(0)
        effects.append(v[0] - v[1])
        for kind in (
            ["pattern", "mean", "nuisance", "blocks"]
            if roi == "ventral"
            else ["pattern", "mean"]
        ):
            x = [features(m[:, mask], kind, d) for d, m in card]
            for a, b in [(0, 1), (1, 0)]:
                r, z = card[a][0], card[b][0]
                scores = fold(x[a], x[b], r, z, kind == "nuisance", kind == "blocks")
                y = z.outcome.values
                delta = (scores[y == 3].mean() - scores[y == 1].mean()) / scores.std()
                validation.append(
                    dict(
                        subject=s,
                        roi=roi,
                        model=kind,
                        source=a + 1,
                        auc=auc(y, scores),
                        separation=delta,
                    )
                )
                if roi == "ventral" and kind == "pattern":
                    null.append(rotate(x[a], x[b], r, z, (offsets[a], offsets[b])))
            if kind in ("blocks", "nuisance"):
                continue
            for src, order in [("pooled", [0, 1]), ("first", [0]), ("second", [1])]:
                y = np.concatenate(
                    [training_target(card[q][0])[0].ravel() for q in order]
                )
                coef = ridge(np.vstack([both(x[q]) for q in order]), y)
                if kind == "pattern" and roi == "ventral" and src == "pooled":
                    np.save(out / "axis.npy", coef - coef.mean())
                for key, ev in data.items():
                    t, i = key
                    raw = features(mats[key], kind, ev) @ coef
                    names, ys, p = dest[key]
                    for k, name in enumerate(names):
                        adjusted = correlation(p, raw, ys[:, k])
                        unadjusted = np.corrcoef(raw, ev[name])[0, 1]
                        row = dict(
                            subject=s,
                            roi=roi,
                            model=kind,
                            source=src,
                            task=t,
                            run=i,
                            target=name,
                            adjusted=adjusted,
                            raw=unadjusted,
                        )
                        if (
                            src == "pooled"
                            and roi == "ventral"
                            and kind == "pattern"
                            and k == 0
                        ):
                            vals = []
                            for ids in draws[key]:
                                _, y1, p1 = projection(ev.iloc[ids], t)
                                vals.append(correlation(p1, raw[ids], y1[:, 0]))
                            row["matched"] = np.mean(vals)
                            low = ev.fd <= 0.5
                            _, y1, p1 = projection(ev[low], t)
                            row["lowfd"] = correlation(p1, raw[low], y1[:, 0])
                        records.append(row)
    return validation, records, np.mean(null, 0), dict(zip(REGS, effects))


def signflip(v):
    a = np.arange(2 ** len(v))[:, None]
    perm = (1 - 2 * ((a >> np.arange(len(v))) & 1)) @ v
    return np.mean(abs(perm) >= abs(v.sum()) - 1e-12)


def main():
    o, *_ = roots()
    ids = roster()[1]
    baseline = check_main()
    with ProcessPoolExecutor(6) as pool:
        v, t, r, e = zip(*pool.map(person, enumerate(ids)))
    source = pd.DataFrame(sum(v, []))
    data = pd.DataFrame(sum(t, []))
    source.to_csv(o / "folds.tsv", sep="\t", index=False)
    data.to_csv(o / "scores.tsv", sep="\t", index=False)
    rows = []
    for (roi, kind), z in source.groupby(["roi", "model"]):
        for k in ["auc", "separation"]:
            for i in [0, 1, 2]:
                u = z if not i else z[z.source == i]
                rows.append(
                    dict(
                        roi=roi,
                        model=kind,
                        source=i,
                        metric=k,
                        **infer(
                            u.groupby("subject")[k].mean(), 0.5 if k == "auc" else 0
                        ),
                    )
                )
    val = pd.DataFrame(rows)
    a = (val.model == "pattern") & (val.source == 0) & (val.metric == "auc")
    val.loc[a & (val.roi != "ventral"), "holm4"] = holm(
        val.loc[a & (val.roi != "ventral"), "p"].values
    )
    put("validation", val)
    null = np.mean(r, axis=0)
    true = val.loc[a & (val.roi == "ventral"), "mean"].item()
    put(
        "rotation",
        [
            dict(
                observed=true,
                draws=len(null),
                center=null.mean(),
                p=(1 + sum(abs(null - 0.5) >= abs(true - 0.5))) / (1 + len(null)),
            )
        ],
    )
    rows = []
    diffs = {}
    for (roi, kind, src), z in data.groupby(["roi", "model", "source"]):
        for est in ["adjusted", "raw", "matched", "lowfd"]:
            for i in [0, 1, 2]:
                u = z if not i else z[z.run == i]
                wide = (
                    u.groupby(["subject", "target"])[est]
                    .mean()
                    .unstack()
                    .dropna(axis=1, how="all")
                )
                if wide.empty:
                    continue
                check(len(wide) == len(ids) and not wide.isna().any().any(), "Unpaired")
                for key, values in wide.items():
                    rec = dict(roi=roi, model=kind, source=src, score=est, run=i)
                    rows.append(dict(**rec, target=key, **infer(values)))
                    if key != "points":
                        delta = wide.points - values
                        rows.append(dict(**rec, target="points-" + key, **infer(delta)))
                        if (
                            est == "adjusted"
                            and src == "pooled"
                            and kind == "pattern"
                            and i == 0
                        ):
                            diffs[roi, key] = delta
    vs = diffs["ventral", "shift_pp"]
    rows.append(
        dict(
            roi="VS-AH",
            model="pattern",
            source="pooled",
            score="adjusted",
            run=0,
            target="points-shift_pp",
            **infer(vs - diffs["anterior", "shift_pp"]),
        )
    )
    d = pd.DataFrame(rows)
    main = (
        (d.source == "pooled")
        & (d.run == 0)
        & (d.score == "adjusted")
        & (d.model == "pattern")
    )
    primary = main & (d.roi == "ventral") & (d.target == "points-shift_pp")
    sec = (
        main
        & (
            (d.roi == "ventral") & d.target.str.startswith("points-")
            | (d.target == "points-shift_pp")
        )
        & ~primary
    )
    check(sec.sum() == 8, "Secondary family")
    d.loc[sec, "holm8"] = holm(d.loc[sec, "p"].values)
    d.loc[primary, "exact_p"] = signflip(vs.values)
    put("transfer", d)
    pair = pd.DataFrame(e)
    put(
        "context",
        [
            dict(support="original", **infer(baseline)),
            dict(support="paired_original", **infer(baseline.loc[ids])),
            dict(support="paired_common", **infer(pair.ventral - pair.anterior)),
        ],
    )
    print("All transfer checks complete")


if __name__ == "__main__":
    main()
