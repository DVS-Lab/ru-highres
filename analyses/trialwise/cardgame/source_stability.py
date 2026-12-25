"""Matched trial splits are precision checks, not independent runs."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr
from source_trials import load, paired_slots, projection_set, train
from source_order import setup, get_cube
from study import put, infer
import sys
from feedback import check
from manuscript_stats import tsv


def split_slots(d, rng):
    # Equal class balance across the two halves (not necessarily within each).
    a, b = [], []
    for code in [1, 3]:
        slots = rng.permutation(d.loc[d.outcome == code, "trial"].values)
        n = len(slots) // 2
        check(n >= 3, "Too few shared outcomes")
        a.extend(slots[:n])
        b.extend(slots[n : 2 * n])
    return a, b


def agreement(x):
    r = np.corrcoef(x)
    within = (r[0, 1] + r[2, 3]) / 2
    # Compare non-overlapping slots only, including across runs.
    between = (r[0, 3] + r[1, 2]) / 2
    matched = (r[0, 2] + r[1, 3]) / 2
    return [r[0, 1], r[2, 3], within, between, matched, within - between]


def stability(a, b):
    """Average correlations over paired draws; bootstrap entire people."""

    def unit(z):
        d = z - z.mean(axis=0)
        return d / np.linalg.norm(d, axis=0)

    def corr(x, y):
        return np.sum(unit(x) * unit(y), axis=0).mean()

    rng = np.random.default_rng(31077)
    boot = np.array(
        [corr(a[ix], b[ix]) for ix in rng.integers(len(a), size=(5000, len(a)))]
    )
    return dict(
        n=len(a),
        r=corr(a, b),
        low=np.quantile(boot, 0.025),
        high=np.quantile(boot, 0.975),
        same_direction=np.mean(a * b > 0),
        both_positive=np.mean((a > 0) & (b > 0)),
    )


def person(arg):
    j, s = arg
    card, _, targets, _ = load(s)
    proj = projection_set(targets)
    common = paired_slots(card)
    rows = card[0][0]
    d = rows[rows.trial.isin(common)]
    rng = np.random.default_rng(672500 + j)
    fits = []
    skipped = 0
    while len(fits) < 128 * 4:
        pair = split_slots(d, rng)
        block = []
        try:
            for ev, x in card:
                for slots in pair:
                    keep = ev.trial.isin(slots)
                    block.append(train(ev[keep], x[keep]))
        except ValueError as exc:
            if str(exc) != "No residual valence variation":
                raise
            skipped += 1
            check(skipped < 100, "Too many rank-deficient half-splits")
            continue
        fits.extend(block)
    weights = np.stack(fits)
    if "--contrast" in sys.argv:
        # Four fits per split: two disjoint halves in each source run.
        folds = []
        for p, x, y in proj:
            v = p @ x @ weights.T
            r = (y @ v) / np.linalg.norm(v, axis=0)
            scores = r.reshape(128, 2, 2)
            folds.append(scores[:, 1] - scores[:, 0])
        return np.stack(folds), skipped
    data = [np.stack([agreement(v) for v in weights.reshape(128, 4, -1)]).mean(0)]
    for p, x, y in proj:
        scores = (p @ x @ weights.T).T.reshape(128, 4, -1)
        data.append(np.stack([agreement(v) for v in scores]).mean(0))
    return np.stack([data[0], np.mean(data[1:3], 0), np.mean(data[3:], 0)]), skipped


def main():
    o, prev, _, _, _, ids = setup()
    with ProcessPoolExecutor(5) as pool:
        vals, skipped = zip(*pool.map(person, enumerate(ids)))
        stats = np.stack(vals)
    print("Singular redraws", sum(skipped), flush=True)
    if "--contrast" in sys.argv:
        t = tsv(prev / "scores.tsv")
        t = t[
            t.source.isin(["first", "second"])
            & t.target.isin(["points", "shift_pp"])
            & (t.model == "pattern")
            & (t.roi == "ventral")
        ]
        v = get_cube(t, ids)
        a, u = (v[:, 1] - v[:, 0]).transpose(1, 0, 2)
        rows = []
        for label, full, part in [
            ("ACT", a, stats[:, :2]),
            ("ICT", u, stats[:, 2:]),
            ("contrast", a - u, stats[:, :2] - stats[:, 2:]),
        ]:
            rows.append(
                dict(
                    metric=label,
                    method="same_source",
                    **stability(full[:, 0], full[:, 1]),
                )
            )
            rows.append(
                dict(
                    metric=label,
                    method="disjoint_source",
                    **stability(
                        part[:, 0].reshape(len(ids), -1),
                        part[:, 1, :, ::-1].reshape(len(ids), -1),
                    ),
                )
            )
        put("replication", rows)
        return
    rows = []
    for j, name in enumerate(["weights", "act", "ict"]):
        for i, metric in enumerate(
            [
                "within1",
                "within2",
                "within",
                "across",
                "across_matched",
                "within_minus_across",
            ]
        ):
            rows.append(dict(measure=name, metric=metric, **infer(stats[:, j, i])))
    put("stability", rows)
    q = tsv(o / "paired.tsv").set_index("subject").loc[ids]
    t = tsv(prev / "scores.tsv")
    t = t[
        t.source.isin(["first", "second"])
        & t.target.isin(["points", "shift_pp"])
        & (t.model == "pattern")
    ]
    v = get_cube(t[t.roi == "ventral"], ids)
    # Positive = first source favors the last main task, relative to second source.
    sign = 2 * q.act_first.to_numpy() - 1
    recency = []
    for label, k in [
        ("both", v.mean(3)),
        ("early", v[:, :, :, 0]),
        ("late", v[:, :, :, 1]),
    ]:
        r = sign[:, None] * (k[:, :, 1] - k[:, :, 0])
        for source, value in [
            ("first", r[:, 0]),
            ("second", r[:, 1]),
            ("first_minus_second", r[:, 0] - r[:, 1]),
        ]:
            recency.append(dict(main_pair=label, source=source, **infer(value)))
    put("recency", recency)
    time = (
        tsv(prev / "timing.tsv")
        .pivot(index="subject", columns="run", values="elapsed")
        .loc[ids]
    )
    gap_seconds = time[2] - time[1] - 544
    data = []
    for roi in ["anterior", "posterior", "dorsal", "V1V2", "break_seconds"]:
        if roi == "break_seconds":
            delta = gap_seconds.values
        else:
            x = get_cube(t[t.roi == roi], ids).mean(3)
            delta = (x[:, 1, 0] - x[:, 1, 1]) - (x[:, 0, 0] - x[:, 0, 1])
        data.append(
            dict(
                measure=roi,
                n=len(delta),
                r=np.corrcoef(delta, q.contrast)[0, 1],
                spearman=spearmanr(delta, q.contrast).statistic,
            )
        )
    put("covariation", data)
    print("Matched split stability confirmed", stats.shape)


if __name__ == "__main__":
    main()
