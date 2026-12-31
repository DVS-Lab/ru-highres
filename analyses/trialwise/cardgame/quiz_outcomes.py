"""Signed change in uncertainty about the bonus questions, and neural readouts."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.special import entr

from bonus_value import accuracy, possible
from cross_task import partial_r
from deck_replay import gain
from evidence import comparisons, LETTERS
from feedback import check
from information_levels import add_frequency
from manuscript_stats import tsv
from meaning import residual_cells
from searchlight import predict
from spatial_pooling import ROIS
from surprise_bridge import history_digest
from transfer import A, ICT, KEYS, centered, folds, targets_for, unit


PRIMARY = ("Q", "S", "U", "P", "K")
FULL = (*PRIMARY, "E", "novel", "recent")
SUBSETS = {"core": ("Q", "S", "U"), "extended": FULL}
RUNS = (1, 2)


def entropy(prob):
    """Average marginal uncertainty, not joint entropy of dependent questions."""
    p = np.clip(prob, 0, 1)
    return (entr(p) + entr(1 - p)).mean(axis=-1) / np.log(2)


def timeline(df):
    counts = np.ones((3, 4), int)
    prior = comparisons(counts)
    start = entropy(prior)
    last = {}
    rows = []
    states = []
    for t in df.itertuples():
        a, letter = int(t.deck) - 1, LETTERS.index(t.outcome)
        x = counts[a] / counts[a].sum()
        check(
            t.exposure == counts[a].sum() - 4 and np.isclose(x[letter], t.p_prior),
            "History mismatch",
        )
        after = possible(counts, a)
        np.testing.assert_allclose(x @ after, prior, atol=1e-10)
        reduction = entropy(prior) - entropy(after)
        new = after[letter]
        clock = 40 * (t.run - 1) + t.trial
        lag = clock - last.get((a, letter), -np.inf)
        rows.append(
            dict(
                Q=reduction[letter],
                E=x @ reduction,
                prior_entropy=entropy(prior),
                post_entropy=entropy(new),
                S=-np.log2(x[letter]),
                U=100 * np.mean(abs(new - prior)),
                P=t.programmed,
                K=t.update_bits,
                novel=float(counts[a, letter] == 1),
                recent=np.exp(-lag / 4),
                accuracy_pp=100 * (accuracy(new) - accuracy(prior)),
            )
        )
        states.append(counts.copy())
        last[a, letter] = clock
        counts[a, letter] += 1
        prior = new
    v = pd.DataFrame(rows)
    np.testing.assert_allclose(v.Q.sum(), start - entropy(prior), atol=1e-10)
    np.testing.assert_allclose(
        v[["S", "U", "accuracy_pp"]],
        df[["surprise_bits", "shift_pp", "change_pp"]],
        atol=1e-8,
    )
    expected = gain(np.stack(states), uncertainty=True)
    np.testing.assert_allclose(
        v.E, expected[np.arange(len(v)), df.deck.to_numpy(int) - 1], atol=1e-10
    )
    return v


def project(q, z):
    a = q @ z
    b = q - a @ np.linalg.pinv(a, rcond=1e-9)
    check(np.trace(b) > 4, "Too little residual support")
    np.testing.assert_allclose(b @ b, b, atol=1e-8)
    return b


def design_values(q, v):
    """A constant nuisance feature has zero contribution in that run."""
    x = q @ v[list(FULL)].to_numpy()
    norms = np.linalg.norm(x, axis=0)
    check(np.all(norms[: len(PRIMARY)] > 1e-8), "Constant primary target")
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 1e-8)


def labels(frame, v):
    """Use one common nuisance projector; extra projections applied symmetrically."""
    (old, p), _ = targets_for(frame, ICT)
    q = p[0]
    cell = residual_cells(q, frame)
    result = {}
    diag = dict(
        n=len(frame),
        increase=int((v.Q < -1e-10).sum()),
        decrease=int((v.Q > 1e-10).sum()),
        mean_Q=v.Q.mean(),
        sd_Q=v.Q.std(),
        mean_E=v.E.mean(),
        df=np.trace(q),
    )
    for key in FULL[len(PRIMARY) :]:
        diag["constant_" + key] = int(np.linalg.norm(q @ v[key].to_numpy()) <= 1e-8)
    for key in PRIMARY:
        x = v[key].to_numpy()
        r = q @ x
        result[key] = (unit(r), q)
        diag["retained_" + key] = (r @ r) / np.sum((x - x.mean()) ** 2)
    np.testing.assert_allclose(
        old[:, :2], np.column_stack([result[k][0] for k in ("P", "U")]), atol=1e-9
    )
    for name, cols in [("core", ("Q", "S", "U")), ("net", ("Q", "S", "U", "P"))]:
        for key in cols:
            other = [k for k in cols if k != key]
            b = project(q, v[other].to_numpy())
            r = b @ result[key][0]
            result[key + "_" + name] = (unit(r), b)
            diag[key + "_" + name + "_share"] = r @ r
    for name, base, cols in [
        ("history", q, ["S", "U", "P", "K", "E", "novel", "recent"]),
        ("cells", cell, ["S", "U"]),
        ("expected", q, ["E"]),
        ("value", q, ["S", "U", "P", "accuracy_pp"]),
    ]:
        b = project(base, v[cols].to_numpy())
        r = b @ result["Q"][0]
        result["Q_" + name] = (unit(r), b)
        diag["Q_" + name + "_share"] = r @ r
    for left, right in [("Q", "S"), ("Q", "U"), ("Q", "P"), ("Q", "K"), ("S", "U")]:
        diag[left + "_" + right] = result[left][0] @ result[right][0]
        diag["raw_" + left + "_" + right] = v[left].corr(v[right])
    return result, diag


def independent(x, labs):
    """Test each ICT run using only its counterpart as the training set."""
    out = []
    for j in RUNS:
        train = x[ICT, 3 - j]
        prediction = predict(
            train, x[ICT, j], labs[ICT, 3 - j][0], np.array([train.shape[-1]])
        )
        out.append(partial_r(prediction, *labs[ICT, j])[0])
    return np.stack(out)


def regional(images, labs, values, names):
    x = {k: centered(v)[None] for k, v in images.items()}
    cross = folds(x, labs)[0]
    within = independent(x, labs)
    means = []
    grams = []
    for j in RUNS:
        y, projs = labs[ICT, j]
        q = projs[0]
        signal = images[ICT, j].mean(1)
        avg = partial_r(signal[None, :, None], y, projs)[0]
        means.append(avg)
        # Readout trained on ACT only, independently of the ICT target.
        a = []
        for i in RUNS:
            train = x[A, i]
            z = predict(train, x[ICT, j], labs[A, i][0], np.array([train.shape[-1]]))
            a.append(unit(q @ z[0, :, 0]))
        expr = np.mean(a, axis=0)
        np.testing.assert_allclose(
            expr @ y[:, : len(PRIMARY)],
            cross[j - 1 : 4 : 2, : len(PRIMARY)].mean(0),
            atol=1e-9,
        )
        design = design_values(q, values[j])
        grams.append([])
        for outcome in (expr, unit(q @ signal)):
            z = np.column_stack([design, outcome])
            grams[-1].append(z.T @ z)
    scores = np.stack(
        [
            np.mean(means, 0),
            within.mean(0),
            cross[:4].mean(0),
            cross[4:].mean(0),
            cross.mean(0),
        ]
    )
    rows = [
        dict(readout=key, **dict(zip(names, row, strict=True)))
        for key, row in zip(
            ("mean", "within", "ACT_to_ICT", "ICT_to_ACT", "transfer"),
            scores,
            strict=True,
        )
    ]
    for j in RUNS:
        for prefix, v in [
            ("within", within[j - 1]),
            ("mean", means[j - 1]),
            ("paired", (cross[3 * (j - 1)] + cross[4 + 3 * (j - 1)]) / 2),
        ]:
            rows.append(
                dict(readout=prefix + str(j), **dict(zip(names, v, strict=True)))
            )
    return rows, cross, np.mean(grams, axis=0)


def person(folder):
    events = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    for (t, i), d in events.items():
        check(d.run.eq(i).all() and d.trial.diff().dropna().gt(0).all(), "Run order")
    for task in (A, ICT):
        beta = np.concatenate([events[task, j].beta_row for j in RUNS])
        np.testing.assert_array_equal(beta, np.arange(len(beta)))
    frames = add_frequency(pd.concat([events[ICT, j] for j in RUNS], ignore_index=True))
    v = timeline(frames)
    for key in ("run", "trial"):
        v[key] = frames[key]
    values = {}
    labs = {}
    diagnostics = []
    digests = {}
    for j in RUNS:
        labs[A, j] = targets_for(events[A, j], A)[0]
        values[j] = v[v.run == j].reset_index(drop=True)
        target, diag = labels(events[ICT, j], values[j])
        names = list(target)
        labs[ICT, j] = (
            np.column_stack([target[k][0] for k in names]),
            np.stack([target[k][1] for k in names]),
        )
        diagnostics.append(dict(subject=folder.name, run=j, **diag))
        digests["history" + str(j)] = history_digest(events[ICT, j])
    scores, raw, grams = [], [], []
    maps = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy", mmap_mode="r") for k in KEYS}
    with np.load(folder / "regions.npz") as masks:
        for roi in ROIS:
            m = masks[roi]
            check(m.dtype == bool and m.sum() > 0, "Invalid mask")
            images = {k: z[:, m] for k, z in maps.items()}
            check(
                all(
                    len(z) == len(events[k]) and np.isfinite(z).all()
                    for k, z in images.items()
                ),
                "Map alignment",
            )
            rows, cross, g = regional(images, labs, values, names)
            grams.append(g)
            for r in rows:
                scores.append(dict(subject=folder.name, roi=roi, voxels=m.sum(), **r))
            for (direction, i, j), r in zip(
                product(["ACT", "ICT"], RUNS, RUNS), cross, strict=True
            ):
                raw.append(
                    dict(
                        subject=folder.name,
                        roi=roi,
                        source=direction,
                        i=i,
                        j=j,
                        **dict(zip(names, r, strict=True)),
                        **digests,
                    )
                )
    return scores, raw, diagnostics, v.assign(subject=folder.name), np.stack(grams)
