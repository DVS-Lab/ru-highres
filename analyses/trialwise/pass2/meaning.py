"""Separate fixed deck-letter contrasts from experience-dependent outcome signals."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from bridge import FOCAL, paired
from continuous import controls
from feedback import check, TASKS
from manuscript_stats import tsv, interval, holm
from prepare import js
from searchlight import predict
from transfer import A, ICT, KEYS, centered, folds, targets_for, unit

NAMES = (
    "probability",
    "negative_shift",
    "prior",
    "log_prior",
    "frequency",
    "recent",
    "relative",
    "utility_change",
    "negative_KL",
    "Z",
    "sum",
)


def history(rows):
    """History is carried across runs; lag counts scheduled ICT trials."""
    counts = np.ones((3, 4))
    last = {}
    result = []
    for row in rows.itertuples():
        d, letter = int(row.deck) - 1, TASKS[ICT].index(row.outcome)
        prior = counts[:, letter] / counts.sum(axis=1)
        n = counts[d].sum() - 4
        check(n == row.exposure and np.isclose(prior[d], row.p_prior), "Wrong history")
        i = 40 * (row.run - 1) + row.trial
        lag = i - last.get((d, letter), -np.inf)
        result.append(
            [
                prior[d],
                np.log(prior[d]),
                (counts[d, letter] - 1) / n if n else 0.25,
                np.exp(-lag / 4),
                np.log(prior[d] / np.delete(prior, d).mean()),
                row.change_pp,
                -row.update_bits,
            ]
        )
        last[d, letter] = i
        counts[d, letter] += 1
    return np.array(result)


def residual_cells(project, rows):
    # Adjust beyond all main effects, including a separate intercept per observed pair.
    cells = pd.get_dummies(rows.deck.astype(str) + ":" + rows.outcome).to_numpy(float)
    z = project @ cells
    return project - z @ np.linalg.pinv(z, rcond=1e-9)


def normalize(z):
    norms = np.linalg.norm(z, axis=0)
    check((norms > 1e-8).all(), "No trial variation")
    return z / norms


def labels(frames):
    signals = history(pd.concat([frames[ICT, i] for i in (1, 2)]))
    offset = 0
    primary, dynamic, alternatives = {}, {}, {}
    diagnostics = []
    for k in KEYS:
        df = frames[k]
        (y, proj), _ = targets_for(df, k[0])
        q = proj[0]
        if k[0] == A:
            primary[k] = dynamic[k] = (y, proj)
            # Maintain the same ACT controls: do not add dummies for digits.
            z = normalize(
                q @ np.column_stack([df.points, df.rpe, abs(df.rpe), df.p_prior])
            )
            np.testing.assert_allclose(z[:, 0], y[:, 0], atol=1e-8)
            alternatives[k] = (z, np.stack([q] * 4))
            continue
        s = signals[offset : offset + len(df)]
        offset += len(df)
        targets = np.column_stack([y[:, 0], -y[:, 1], normalize(q @ s), y[:, 2:4]])
        primary[k] = targets, np.stack([q] * len(NAMES))
        alternatives[k] = y[:, 2:3], proj[2:3]
        p = residual_cells(q, df)
        within = p @ targets
        check(np.trace(p) > 5 and np.linalg.norm(within[:, 0]) < 1e-7, "Cell support")
        np.testing.assert_allclose(p @ p, p, atol=1e-8)
        # P is constant within cell. Residual Z and residual -U coincide.
        dynamic[k] = normalize(within[:, 1:-1]), np.stack([p] * (len(NAMES) - 2))
        np.testing.assert_allclose(dynamic[k][0][:, 0], dynamic[k][0][:, -1], atol=1e-7)
        diagnostics.append(
            dict(
                df=np.trace(p),
                **{
                    f"{name}_{metric}": v
                    for j, name in enumerate(NAMES)
                    for metric, v in (
                        ("Z", targets[:, j] @ y[:, 2]),
                        ("remaining", within[:, j] @ within[:, j]),
                    )
                },
            )
        )
    stats = pd.DataFrame(diagnostics).mean().to_dict()
    for j, key in enumerate(("RPE", "unsigned_RPE", "prior"), start=1):
        stats["points_" + key] = np.mean(
            [z[:, 0] @ z[:, j] for (t, _), (z, q) in alternatives.items() if t == A]
        )
    return primary, dynamic, alternatives, stats


def readout(x, labs, j):
    """ACT-only direction; average the two independently trained unit test predictions."""
    q = labs[ICT, j][1][0]
    output = []
    for i in (1, 2):
        a = x[A, i]
        fit = predict(a, x[ICT, j], labs[A, i][0], np.array([a.shape[-1]]))
        output.append(unit(q @ fit[0, :, 0]))
    return np.mean(output, axis=0)


def prospective(df, z, roi):
    deck = df.deck.to_numpy()
    eligible = np.where(np.diff(df.trial.to_numpy()) == 1)[0]
    stay = (deck[eligible] == deck[eligible + 1]).astype(float)
    np.testing.assert_array_equal(stay, df.stay_next.to_numpy()[eligible])
    check(len(eligible) == df.stay_next.notna().sum(), "Invalid next choice")
    c = controls(df, "programmed", "feedback", True)
    c = np.column_stack([c, np.log1p(df.exposure)])[eligible]
    scores = np.column_stack([z, roi])[eligible]
    result = {}
    for label, base in (("adjusted", c), ("net_Z", np.column_stack([c, scores[:, 0]]))):
        q = np.eye(len(c)) - base @ np.linalg.pinv(base, rcond=1e-10)
        check(np.trace(q) > 4, "Too few adjacent choices")
        target = q @ stay
        # Constant stay outcomes supply no partial correlation; never impute zero.
        if np.linalg.norm(target) < 1e-8:
            return {}
        for j, name in enumerate(("Z", "VS", "AH", "difference")):
            if j == 0 and label == "net_Z":
                continue
            result[label + "_" + name] = unit(target) @ unit(q @ scores[:, j])
    return result


def person(folder):
    frames = {k: tsv(folder / f"{k[0]}_{k[1]}.tsv") for k in KEYS}
    base, cells, act, diagnostics = labels(frames)
    maps = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy") for k in KEYS}
    cubes = {}
    neural = {}
    with np.load(folder / "regions.npz") as masks:
        for r in FOCAL:
            x = {k: centered(v[:, masks[r]])[None] for k, v in maps.items()}
            for name, labs in (("ICT", base), ("cell", cells), ("ACT", act)):
                raw = folds(x, labs)[0]
                cubes[r, name] = np.stack(
                    [raw[:4].mean(0), raw[4:].mean(0), paired(raw).mean(axis=(0, 1))]
                )
            for j in (1, 2):
                neural[r, j] = readout(x, base, j)
            np.testing.assert_allclose(
                cubes[r, "ICT"][0],
                np.mean([neural[r, j] @ base[ICT, j][0] for j in (1, 2)], axis=0),
                atol=1e-8,
            )
    behavior = []
    for j in (1, 2):
        v, a = [neural[r, j] for r in FOCAL]
        behavior.append(
            prospective(
                frames[ICT, j], base[ICT, j][0][:, -2], np.column_stack([v, a, v - a])
            )
        )
    return cubes, diagnostics, behavior


def comparisons(data):
    diffs = {}
    for family, names in (
        ("ACT", ("points", "RPE", "unsigned_RPE", "prior")),
        ("ICT", NAMES),
        ("cell", NAMES[1:-1]),
    ):
        region = np.stack([d["ventral", family] - d["anterior", family] for d in data])
        for j, name in enumerate(names):
            diffs[family + "_" + name] = region[:, :, j]
    results = []
    contrasts = [("ACT_points", "ACT_" + k) for k in ("RPE", "unsigned_RPE", "prior")]
    contrasts.extend(
        ("ICT_prior", "ICT_" + k)
        for k in ("probability", "negative_shift", "recent", "utility_change")
    )
    contrasts.append(("ICT_Z", "cell_Z"))
    for i, direction in enumerate(("ACT", "ICT", "both")):
        rows = [
            dict(
                train=direction,
                left=a,
                right=b,
                **interval((diffs[a] - diffs[b])[:, i]),
            )
            for a, b in contrasts
        ]
        for row, adj in zip(rows, holm([r["p"] for r in rows]), strict=True):
            results.append(dict(**row, holm8=adj))
    return pd.DataFrame(results)


def aggregate(data):
    stats = []
    for family, columns in (
        ("ICT", NAMES),
        ("cell", NAMES[1:-1]),
        ("ACT", ("points", "RPE", "unsigned_RPE", "prior")),
    ):
        v, a = [np.stack([x[r, family] for x in data]) for r in FOCAL]
        for region, x in zip(("VS", "AH", "difference"), (v, a, v - a), strict=True):
            for direction, z in zip(
                ("ACT", "ICT", "both"), x.transpose(1, 2, 0), strict=True
            ):
                rows = [
                    dict(
                        family=family,
                        roi=region,
                        train=direction,
                        target=name,
                        **interval(y),
                    )
                    for name, y in zip(columns, z, strict=True)
                ]
                if family == "cell":
                    # Residual Z is exactly residual negative shift.
                    rows = rows[:-1]
                for row, adj in zip(
                    rows, holm([item["p"] for item in rows]), strict=True
                ):
                    stats.append(dict(**row, holm=adj))
    return pd.DataFrame(stats)


def main(root, out):
    cohort = js(root / "groups.json")["screen19"]
    with ProcessPoolExecutor(8) as pool:
        runs = list(pool.map(person, [root / "cache" / s for s in cohort]))
    data, diagnostics, behavior = zip(*runs, strict=True)
    ref = tsv(out / "bridge.tsv")
    for r in FOCAL:
        scores = np.stack([d[r, "ICT"][2] for d in data])
        np.testing.assert_allclose(
            scores[:, 0] + scores[:, 1], ref[r + "_T"], atol=1e-7
        )
        np.testing.assert_allclose(scores[:, -2], ref[r + "_cross"], atol=1e-7)

    def summary(frame):
        return pd.DataFrame(
            [dict(metric=k, **interval(v.dropna())) for k, v in frame.items()]
        )

    descriptives = pd.DataFrame(diagnostics)
    descriptives.loc[:, "probability_remaining"] = 0.0
    descriptives.loc[:, "sum_Z"] = 0.0
    descriptives.loc[:, "Z_Z"] = 1.0
    descriptives.agg(["mean", "std", "min", "max"]).T.rename_axis(
        "metric"
    ).reset_index().to_csv(
        out / "export/dimensions.tsv", sep="\t", index=False, mode="x"
    )
    choice = pd.DataFrame([pd.DataFrame(x).mean() for x in behavior])
    stats = summary(choice)
    stats["holm"] = holm(stats.p.to_numpy())
    stats["usable_runs"] = sum(bool(row) for pair in behavior for row in pair)
    stats.to_csv(out / "export/prospective.tsv", sep="\t", index=False, mode="x")
    aggregate(data).to_csv(out / "export/meaning.tsv", sep="\t", index=False, mode="x")
    comparisons(data).to_csv(
        out / "export/comparisons.tsv", sep="\t", index=False, mode="x"
    )
    print("Verified transfer and choice identities")


if __name__ == "__main__":
    main(Path(os.environ["W"]), Path(os.environ["OUT"]))
