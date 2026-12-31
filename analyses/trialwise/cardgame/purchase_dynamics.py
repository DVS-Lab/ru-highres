"""Distinguish movement toward information from a reversal of preference."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import binomtest, rankdata, t

from feedback import check
from learning_order import fit, standard, within, resample, cor
from manuscript_stats import tsv
from premium_prediction import REGIONS, timing_measures, press, gains, compare
from study import infer

ROIS = list(REGIONS)
QUARTERS = ["q1", "q2", "q3", "q4"]


def slope_weights(time):
    centered = time - time.mean()
    return centered / (centered @ centered)


def measures(c, e):
    prev = timing_measures(c, e)
    pos = np.arange(108)
    info = np.where(c == 1, 1.0 - e, e)
    w = np.zeros(len(c))
    slopes = []
    for k in (1, 2):
        mask = c == k
        weight = slope_weights(pos[mask] / 107)
        w[mask] = weight / 2
        slopes.append(weight @ e[mask])
    point, letter = slopes
    result = dict(
        slope=w @ info,
        raw_slope=slope_weights(pos / 107) @ info,
        point_premium=point,
        info_premium=letter,
        generic_premium=(point + letter) / 2,
    )
    np.testing.assert_allclose(result["slope"], prev["linear_decline"] / 2, atol=1e-12)
    for name, mask in [("early", pos < 54), ("late", pos >= 54)] + [
        (name, pos // 27 == i) for i, name in enumerate(QUARTERS)
    ]:
        check(all(np.any(mask & (c == k)) for k in (1, 2)), "Missing condition in bin")
        a, b = (e[mask & (c == k)].mean() for k in (1, 2))
        result[name] = 0.5 + (b - a) / 2
        result["raw_" + name] = info[mask].mean()
        result["act_" + name] = a
        result["ict_" + name] = b
    result["after_q1"] = result["q4"] - result["q2"]
    result["ict_after_q1"] = result["ict_q4"] - result["ict_q2"]
    for prefix in ("", "raw_"):
        early, late = result[prefix + "early"], result[prefix + "late"]
        result[prefix + "change"] = late - early
        result[prefix + "cross"] = float(early < 0.5 and late > 0.5)
        result[prefix + "reverse"] = float(early > 0.5 and late < 0.5)
    np.testing.assert_allclose(
        result["change"], prev["early_minus_late"] / 2, atol=1e-12
    )
    np.testing.assert_allclose(info.mean(), (1 - prev["full"]) / 2, atol=1e-12)
    return result, w, info


def read(folder, b):
    rows = []
    rng = np.random.default_rng(261231)
    # Shuffle purchase order separately for each person and premium condition.
    simulated = np.zeros((19999, len(b)))
    rotations = np.zeros_like(simulated)
    shifts = np.random.default_rng(261232)
    for j, s in enumerate(b.index):
        code = s.removeprefix("sub-")
        check(code.isdigit(), "Invalid code")
        trials = pd.DataFrame(
            loadmat(folder / code / f"{code}_wtp.mat", simplify_cells=True)["data"]
        )
        check(
            (np.diff(trials.decisionphase_onset) > 0).all()
            and (np.diff(trials.RT_onset) > 0).all(),
            "Invalid event order",
        )
        c = trials.condition.to_numpy()
        e = trials.exchange.to_numpy(dtype=float)
        row, weights, info = measures(c, e)
        np.testing.assert_allclose(
            [e[c == 1].mean(), e[c == 2].mean(), 1 - 2 * info.mean()],
            b.loc[s, ["act_premium", "ict_premium", "wtp"]].to_numpy(float),
            atol=1e-12,
        )
        rows.append(row)
        offsets = shifts.integers(108, size=len(rotations))
        # Move both choice and premium condition together; preserve serial runs.
        for offset in range(108):
            order = np.roll(np.arange(len(c)), offset)
            change = 0.0
            for k in (1, 2):
                ix = order[c[order] == k]
                time = np.flatnonzero(c[order] == k) / 107
                change += slope_weights(time) @ info[ix] / 2
            rotations[offsets == offset, j] = change
        for k in (1, 2):
            mask = c == k
            shuf = rng.permuted(np.tile(info[mask], (len(simulated), 1)), axis=1)
            simulated[:, j] += shuf @ weights[mask]
    return pd.DataFrame(rows, index=b.index), (simulated, rotations)


def partial(v, g):
    a = within(v, g)
    den = np.linalg.norm(a)
    check(den > 1e-10, "No within-order variation")
    return a / den


def probability(null, observed):
    return (1 + (null >= observed - 1e-12).sum()) / (1 + len(null))


def association(y, g, x, perm, temporal=None):
    # Permute each person's outcome once per draw, shared across all regions.
    z = np.column_stack([partial(x[r + "_U"].to_numpy(), g) for r in ROIS])
    value = partial(y, g)
    r = value @ z
    null = abs(value[perm] @ z)
    baseline = press(g) @ y
    for j, roi in enumerate(ROIS):
        feature = standard(x[roi + "_U"].to_numpy())
        beta, half, err, deleted = fit(y, g, feature)
        gain = gains(baseline, err)
        null_gain = gains(baseline[perm], y[perm] @ press(g, feature).T)
        paired = dict(
            n=len(y),
            region=roi,
            r=r[j],
            slope=beta[2],
            low=beta[2] - half[2],
            high=beta[2] + half[2],
            loo_min=deleted[2].min(),
            loo_max=deleted[2].max(),
            p=probability(null[:, j], abs(r[j])),
            max4=probability(null.max(1), abs(r[j])),
            gain=gain,
            p_gain=probability(null_gain, gain),
        )
        if temporal is not None:
            coeff, width, _, _ = fit(y, g, feature, g * feature)
            shuffled = abs(temporal[0] @ z[:, j])
            rotated = abs(temporal[1] @ z[:, j])
            paired.update(
                p_time=probability(shuffled, abs(y @ z[:, j])),
                p_rotate=probability(rotated, abs(y @ z[:, j])),
                act_first=cor(standard(y[~g]), standard(feature[~g])),
                ict_first=cor(standard(y[g]), standard(feature[g])),
                interaction=coeff[-1],
                interaction_low=coeff[-1] - width[-1],
                interaction_high=coeff[-1] + width[-1],
                rank_r=partial(rankdata(y), g) @ partial(rankdata(feature), g),
            )
        yield paired


def conditional(d, g, x):
    for name, initial, target in [
        ("late_given_early", "early", "late"),
        ("remaining_change_given_q1", "q1", "after_q1"),
        ("ict_late_given_early", "ict_early", "ict_late"),
        ("ict_remaining_given_q1", "ict_q1", "ict_after_q1"),
    ]:
        a = d[initial].to_numpy()
        y = d[target].to_numpy()
        ref = press(g, a) @ y
        for r in ROIS:
            beta, half, err, _ = fit(y, g, a, standard(x[r + "_U"].to_numpy()))
            yield dict(
                test=name,
                region=r,
                n=len(y),
                slope=beta[-1],
                low=beta[-1] - half[-1],
                high=beta[-1] + half[-1],
                gain=gains(ref, err),
            )


def at_levels(y, g, feature):
    """Predictions standardized to the observed order mix; HC3 intervals."""
    z = np.column_stack([np.ones(len(y)), g, standard(feature)])
    op = np.linalg.pinv(z)
    err = press(g, feature) @ y
    for level in (-1, 0, 1):
        w = np.array([1, g.mean(), level]) @ op
        estimate = w @ y
        delta = t.ppf(0.975, len(y) - 3) * np.linalg.norm(w * err)
        yield dict(
            level=level, estimate=estimate, low=estimate - delta, high=estimate + delta
        )


def counts(d):
    for prefix in ["", "raw_"]:
        a = d[prefix + "early"]
        b = d[prefix + "late"]
        f = int(d[prefix + "cross"].sum())
        r = int(d[prefix + "reverse"].sum())
        yield dict(
            type=prefix or "balanced",
            n=len(a),
            points_to_info=f,
            info_to_points=r,
            sustained_points=int(((a < 0.5) & (b < 0.5)).sum()),
            sustained_info=int(((a > 0.5) & (b > 0.5)).sum()),
            tie=int(((a == 0.5) | (b == 0.5)).sum()),
            toward_info=int((b > a + 1e-12).sum()),
            toward_points=int((b < a - 1e-12).sum()),
            direction_p=binomtest(f, f + r).pvalue if f + r else 1.0,
        )


def switchers(d, b):
    """Condition on initially favoring points and both order-specific event counts."""
    for prefix in ("", "raw_"):
        eligible = d[prefix + "early"] < 0.5
        y = d.loc[eligible, prefix + "cross"].to_numpy()
        g = b.loc[eligible, "ict_first"].to_numpy()
        assignments = [
            list(combinations(np.flatnonzero(mask), int(y[mask].sum())))
            for mask in (~g, g)
        ]
        cases = np.asarray([a + c for a, c in product(*assignments)], dtype=int)
        z = np.column_stack(
            [partial(b.loc[eligible, r + "_U"].to_numpy(), g) for r in ROIS]
        )
        scale = np.linalg.norm(within(y, g))
        check(scale > 1e-10, "Uninformative switch count")
        r = y @ z / scale
        null = abs(z[cases].sum(axis=1) / scale)
        for j, roi in enumerate(ROIS):
            yield dict(
                type=prefix or "balanced",
                region=roi,
                n=len(y),
                switches=int(y.sum()),
                assignments=len(cases),
                r=r[j],
                p=(null[:, j] >= abs(r[j]) - 1e-12).mean(),
                max4=(null.max(1) >= abs(r[j]) - 1e-12).mean(),
            )


def generalization(x, g, y, perm):
    """Train on one entire task order, then predict the other without recalibration."""
    draws = np.vstack([y, y[perm]])
    for roi in ROIS:
        u = x[roi + "_U"].to_numpy()
        design = np.column_stack([np.ones(len(g)), u])
        loss = np.zeros_like(draws)
        baseline = np.zeros_like(draws)
        stats = {}
        for name, test in [("act_first", ~g), ("ict_first", g)]:
            train = ~test
            prediction = (
                draws[:, train] @ (design[test] @ np.linalg.pinv(design[train])).T
            )
            loss[:, test] = draws[:, test] - prediction
            baseline[:, test] = draws[:, test] - draws[:, train].mean(
                axis=1, keepdims=True
            )
            stats[name + "_gain"] = gains(baseline[0, test], loss[0, test])
            local = u[test]
            z = y[test]
            deleted = [
                np.corrcoef(np.delete(local, j), np.delete(z, j))[0, 1]
                for j in range(len(z))
            ]
            stats[name + "_min_r"] = min(deleted)
            stats[name + "_max_r"] = max(deleted)
        gain = gains(baseline, loss)
        yield dict(
            region=roi,
            n=len(y),
            cross_order_gain=gain[0],
            p_gain=probability(gain[1:], gain[0]),
            **stats,
        )


def run(b, d, simulated):
    g = b.ict_first.to_numpy()
    perm = resample(g, 99999)
    tables = {}
    tables["counts"] = list(counts(d))
    tables["switchers"] = list(switchers(d, b))
    tables["levels"] = [
        dict(measure=k, region=r, **v)
        for r in ROIS
        for k in [
            "early",
            "late",
            "change",
            "ict_early",
            "ict_late",
            "act_early",
            "act_late",
            *QUARTERS,
            *["ict_" + q for q in QUARTERS],
            *["act_" + q for q in QUARTERS],
        ]
        for v in at_levels(d[k].to_numpy(), g, b[r + "_U"].to_numpy())
    ]
    summaries = []
    for k in d:
        a = d[k].to_numpy()
        ref = 0.0 if k.endswith(("slope", "premium", "change", "after_q1")) else 0.5
        if not k.endswith(("cross", "reverse")):
            summaries.append(dict(measure=k, **infer(a, ref)))
    tables["means"] = summaries
    effects = []
    for key in [
        "slope",
        "change",
        "early",
        "late",
        "point_premium",
        "info_premium",
        "generic_premium",
        "raw_slope",
        "raw_change",
        "cross",
        "raw_cross",
        "after_q1",
        "act_early",
        "act_late",
        "ict_early",
        "ict_late",
        "ict_after_q1",
    ]:
        y = d[key].to_numpy()
        if np.linalg.norm(within(y, g)) < 1e-10:
            continue
        rows = association(
            y,
            g,
            b,
            perm if key == "slope" else perm[:9999],
            simulated if key == "slope" else None,
        )
        effects.extend(dict(measure=key, **row) for row in rows)
    tables["effects"] = effects
    tables["conditional"] = list(conditional(d, g, b))
    y = d.slope.to_numpy()
    tables["paired"] = compare(b, y, g)
    tables["order_check"] = list(generalization(b, g, y, perm[:9999]))
    pooled = pd.DataFrame(
        {"hippocampus_U": (b.AH_U + b.PH_U) / 2, "striatum_U": (b.VS_U + b.DS_U) / 2}
    )
    tables["pooled"] = compare(pooled, y, g, [("hippocampus", "striatum")])
    for k in ["hippocampus", "striatum"]:
        v = pooled[k + "_U"].to_numpy()
        r = partial(y, g) @ partial(v, g)
        tables["pooled"][0][k + "_r"] = r
        tables["pooled"][0][k + "_p"] = probability(
            abs(partial(y, g)[perm] @ partial(v, g)), abs(r)
        )
    return tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("previous", "behavior", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    b = tsv(a.previous / "final/private.tsv").set_index(
        "subject", verify_integrity=True
    )
    check(
        len(b) == 19 and b.ict_first.dtype == bool and b.ict_first.sum() == 8,
        "Order audit",
    )
    d, null = read(a.behavior, b)
    tables = run(b, d, null)
    prior = tsv(a.previous / "final/aggregate/timing.tsv").set_index(
        ["target", "region"]
    )
    for rec in tables["effects"]:
        if rec["measure"] in ("slope", "change"):
            key = "linear_decline" if rec["measure"] == "slope" else "early_minus_late"
            expected = prior.loc[(key, rec["region"])]
            np.testing.assert_allclose(
                [rec["slope"] * 2, rec["gain"]],
                [expected.slope, expected.gain],
                rtol=0,
                atol=1e-10,
            )
    a.output.mkdir(exist_ok=False, parents=True, mode=0o700)
    d.join(b[["ict_first", *[k + "_U" for k in ROIS]]]).to_csv(
        a.output / "private.tsv", sep="\t"
    )
    (a.output / "aggregate").mkdir()
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(
            a.output / "aggregate" / (key + ".tsv"), sep="\t", index=False
        )


if __name__ == "__main__":
    main()
