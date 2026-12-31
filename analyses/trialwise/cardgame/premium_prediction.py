"""Order-aware held-person prediction of the archived premium-choice contrast."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from feedback import check
from learning_order import cor, fit, resample, standard, within
from main_context import METRICS
from manuscript_stats import tsv
from study import infer

REGIONS = dict(AH="anterior", PH="posterior", VS="ventral", DS="dorsal")
PREVIOUS = METRICS + ["train_ACT", "train_ICT", "final_pair", "omit_final"]


def regions(f, b, ref):
    f = f.loc[(f.model == 24) & f.subject.isin(b.index) & f.roi.isin(REGIONS.values())]
    keys = ["subject", "roi", "source", "i", "j"]
    check(
        len(f) == len(b) * 8 * len(REGIONS)
        and not f.duplicated(keys).any()
        and f.source.isin(["ACT", "ICT"]).all()
        and f.i.isin([1, 2]).all()
        and f.j.isin([1, 2]).all()
        and np.isfinite(f[["P", "U"]]).all().all(),
        "Incomplete or duplicated folds",
    )
    reference = ref.query(
        "group=='screen19' and spec=='primary' and model==24 and direction=='both'"
    ).set_index(["roi", "metric"])
    x = pd.DataFrame(index=b.index)
    for r, label in REGIONS.items():
        rows = f[f.roi == label]
        for target in ["P", "U", "T"]:
            name = r if target == "T" else r + "_" + target
            if target == "T":
                x[name] = x[r + "_P"] - x[r + "_U"]
            else:
                x[name] = rows.groupby("subject")[target].mean().loc[b.index]
            if name in b:
                np.testing.assert_allclose(x[name], b[name], rtol=0, atol=1e-10)
            saved = reference.loc[(label, target)]
            np.testing.assert_allclose(
                [x[name].mean(), x[name].std()],
                [saved["mean"], saved["mean"] * np.sqrt(saved.n) / saved.t],
                atol=1e-10,
            )
        if r == "AH":
            for source in ["ACT", "ICT"]:
                x["train_" + source + "_AH_U"] = (
                    rows[rows.source == source].groupby("subject").U.mean().loc[b.index]
                )
    return x


def press(*cols):
    """Fixed OLS design -> linear map from outcomes to true deletion errors."""
    z = np.column_stack([np.ones(len(cols[0])), *cols])
    check(np.linalg.matrix_rank(z) == z.shape[1], "Dependent predictors")
    m = np.eye(len(z)) - z @ np.linalg.pinv(z)
    check(np.diag(m).min() > 1e-9, "Isolated participant")
    return m / np.diag(m)[:, None]


def gains(base, full):
    return 1 - (full**2).sum(axis=-1) / (base**2).sum(axis=-1)


def evaluate(y, g, x, shuffled):
    base = press(g)
    full = press(g, x)
    e0, e1 = base @ y, full @ y
    gain = gains(e0, e1)
    null = gains(shuffled @ base.T, shuffled @ full.T)
    beta, half, err, deletion = fit(y, g, standard(x))
    np.testing.assert_allclose(err, e1, atol=1e-10)
    slope = beta[2]
    r = cor(within(y, g), within(x, g))
    minus = []
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        minus.append(gains(press(g[keep]) @ y[keep], press(g[keep], x[keep]) @ y[keep]))
    return dict(
        n=len(y),
        partial_r=r,
        slope=slope,
        low=slope - half[2],
        high=slope + half[2],
        slope_min=deletion[2].min(),
        slope_max=deletion[2].max(),
        raw_r=cor(standard(y), standard(x)),
        order_rmse=np.mean(e0**2) ** 0.5,
        rmse=np.mean(e1**2) ** 0.5,
        order_mae=abs(e0).mean(),
        mae=abs(e1).mean(),
        improved=(abs(e1) < abs(e0)).sum(),
        gain=gain,
        p_gain=(1 + (null >= gain - 1e-12).sum()) / (1 + len(null)),
        gain_min=min(minus),
        gain_max=max(minus),
        positive_deletions=sum(np.array(minus) > 0),
    )


def nested_errors(y, g, x):
    """Select one predictor using only the training order-residualized correlation."""
    ys = np.atleast_2d(y)
    errors = np.empty_like(ys, dtype=float)
    chosen = np.empty_like(ys, dtype=int)
    for i in range(len(g)):
        keep = np.arange(len(g)) != i
        z = np.column_stack([np.ones(len(g)), g])
        projection = np.linalg.pinv(z[keep])
        center = np.eye(keep.sum()) - z[keep] @ projection
        features = center @ x[keep]
        length = np.linalg.norm(features, axis=0)
        check(length.min() > 1e-10, "Training predictors constant within order")
        # Training y norm is common across features. No held-out row in selection.
        strength = (ys[:, keep] @ features) / length
        best = np.argmax(abs(strength), axis=1)
        chosen[:, i] = best
        test = x[i] - z[i] @ projection @ x[keep]
        offset = ys[:, keep] @ (z[i] @ projection)
        pred = offset + strength[np.arange(len(ys)), best] * test[best] / length[best]
        errors[:, i] = ys[:, i] - pred
    return errors, chosen


def selection(y, g, x, permuted):
    draw = np.vstack([y, permuted])
    e0 = draw @ press(g).T
    errors, best = nested_errors(draw, g, x)
    gain = gains(e0, errors)
    maxima = np.stack([gains(e0, draw @ press(g, a).T) for a in x.T]).max(axis=0)
    fixed = gains(e0[0], press(g, x[:, PREVIOUS.index("AH_U")]) @ y)
    return dict(
        n=len(y),
        permutations=len(permuted),
        nested_gain=gain[0],
        nested_rmse=np.mean(errors[0] ** 2) ** 0.5,
        nested_p=(1 + (gain[1:] >= gain[0] - 1e-12).sum()) / len(draw),
        fixed_ah_max_p=(1 + (maxima[1:] >= fixed - 1e-12).sum()) / len(draw),
        **{"selected_" + k: int((best[0] == j).sum()) for j, k in enumerate(PREVIOUS)},
    )


def compare(x, y, g, pairs=(("AH", "PH"), ("AH", "VS"), ("AH", "DS"), ("VS", "DS"))):
    # Resample all regional outcomes together, preserving task order and pairing.
    idx = np.vstack([np.arange(len(g)), resample(g, 20000, True)])

    def norm(v):
        w = v[idx].astype(float)
        for mask in (g, ~g):
            w[:, mask] -= w[:, mask].mean(1, keepdims=True)
        norm = np.linalg.norm(w, axis=1, keepdims=True)
        return w / np.where(norm > 1e-10, norm, np.nan)

    target = norm(y)
    labels = {r for pair in pairs for r in pair}
    assoc = {r: (norm(x[r + "_U"].to_numpy()) * target).sum(1) for r in labels}
    rows = []
    for a, b in pairs:
        delta = assoc[a] - assoc[b]
        lo, hi = np.nanquantile(delta[1:], [0.025, 0.975])
        rows.append(
            dict(
                a=a,
                b=b,
                n=len(y),
                partial_r_delta=delta[0],
                low=lo,
                high=hi,
                valid=np.isfinite(delta[1:]).sum(),
            )
        )
    return rows


def anatomy(x):
    for target in ["P", "U", "T"]:
        v = {roi: x[roi if target == "T" else roi + "_" + target] for roi in REGIONS}
        for a, b in [
            ("AH", "PH"),
            ("VS", "DS"),
            ("VS", "AH"),
            ("VS", "PH"),
            ("DS", "AH"),
            ("DS", "PH"),
        ]:
            v[a + "-" + b] = v[a] - v[b]
        v["str-hip"] = (v["VS"] + v["DS"] - v["AH"] - v["PH"]) / 2
        for k, value in v.items():
            yield dict(roi=k, metric=target, **infer(value))


def timing_measures(condition, exchange):
    """Compare equal clock halves and continuous time within each premium type."""
    c, e = np.asarray(condition), np.asarray(exchange, float)
    check(
        c.shape == e.shape == (108,)
        and (c == 1).sum() == (c == 2).sum() == 54
        and np.isin(e, [0, 1]).all(),
        "WTP trial support",
    )
    pos = np.arange(len(c))
    early, late = pos < 54, pos >= 54

    def contrast(mask):
        check(all(np.sum(mask & (c == k)) > 0 for k in (1, 2)), "Empty premium cell")
        return e[mask & (c == 1)].mean() - e[mask & (c == 2)].mean()

    # Linear change from first to last trial, signed early minus late.
    def change(k):
        i = c == k
        return -np.polyfit(pos[i] / 107, e[i], 1)[0]

    return dict(
        full=contrast(pos >= 0),
        early54=contrast(early),
        late54=contrast(late),
        early_minus_late=contrast(early) - contrast(late),
        linear_decline=change(1) - change(2),
    )


def timing(b, x, folder):
    vals = []
    for key in b.index:
        code = key.removeprefix("sub-")
        check(code.isdigit(), "Invalid study code")
        w = loadmat(folder / code / f"{code}_wtp.mat", simplify_cells=True)["data"]
        vals.append(
            timing_measures([t["condition"] for t in w], [t["exchange"] for t in w])
        )
    d = pd.DataFrame(vals, index=b.index)
    np.testing.assert_allclose(d.pop("full"), b.wtp, atol=1e-10)
    g = b.ict_first.to_numpy()
    perm = resample(g, 9999)
    for name, v in d.items():
        y = v.to_numpy()
        for r in REGIONS:
            yield dict(
                target=name, region=r, **evaluate(y, g, x[r + "_U"].to_numpy(), y[perm])
            )


def run(b, x):
    g = b.ict_first.to_numpy()
    y = b.wtp.to_numpy()
    ah = x.AH_U.to_numpy()
    perm = resample(g, 99999)
    scores = []
    preds = pd.DataFrame(index=b.index)
    preds["order"] = y - press(g) @ y
    for k in x:
        a = x[k].to_numpy()
        result = evaluate(y, g, a, y[perm])
        scores.append(dict(feature=k, target="wtp", **result))
        preds[k] = y - press(g, a) @ y
    outcomes = {
        k: b[k] for k in ["act_premium", "ict_premium", "wtp_first", "wtp_last"]
    }
    outcomes["first_minus_last"] = b.wtp_first - b.wtp_last
    outcomes["overall_premium"] = (b.act_premium + b.ict_premium) / 2
    for k, values in outcomes.items():
        u = values.to_numpy()
        stats = evaluate(u, g, ah, u[perm])
        scores.append(dict(feature="AH_U", target=k, **stats))
    conditional = []
    for k in ["PH_U", "AH_P", "VS_U", "DS_U"]:
        a = x[k].to_numpy()
        coeff, half, e, _ = fit(y, g, standard(a), standard(ah))
        e0 = press(g, a) @ y
        conditional.append(
            dict(
                control=k,
                n=len(g),
                slope=coeff[-1],
                low=coeff[-1] - half[-1],
                high=coeff[-1] + half[-1],
                gain_over_control=gains(e0, e),
            )
        )
    selected = selection(y, g, b[PREVIOUS].to_numpy(), y[perm[:9999]])
    selected["constant_rmse"] = (
        np.mean(((y - y.mean()) * len(y) / (len(y) - 1)) ** 2) ** 0.5
    )
    selected["unadjusted_rmse"] = np.mean((press(ah) @ y) ** 2) ** 0.5
    selected["gain_vs_constant"] = (
        1 - np.mean((preds.AH_U - y) ** 2) / selected["constant_rmse"] ** 2
    )
    # Compare slopes directly; a common model's errors by order do not test moderation.
    coef, half, _, _ = fit(y, g, standard(ah), g * standard(ah))
    selected.update(
        interaction=coef[3],
        interaction_low=coef[3] - half[3],
        interaction_high=coef[3] + half[3],
    )
    by_order = []
    for label, keep in [("ACT_first", ~g), ("ICT_first", g)]:
        a, u = ah[keep], y[keep]
        slope, half, err, _ = fit(u, standard(ah)[keep])
        by_order.append(
            dict(
                order=label,
                n=len(a),
                r=cor(standard(a), standard(u)),
                slope=slope[-1],
                low=slope[-1] - half[-1],
                high=slope[-1] + half[-1],
                shared_model_gain=gains(
                    (preds.order - y).to_numpy()[keep],
                    (preds.AH_U - y).to_numpy()[keep],
                ),
                separate_model_gain=gains((u - u.mean()) * len(u) / (len(u) - 1), err),
            )
        )
    return dict(
        prediction=scores,
        selection=[selected],
        conditional=conditional,
        specificity=compare(x, y, g),
        transfer=list(anatomy(x)),
        by_order=by_order,
    ), preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("postscan", "folds", "reference", "output", "behavior"):
        parser.add_argument("--" + name, required=True, type=Path)
    a = parser.parse_args()
    roster = json.loads((a.postscan / "groups.json").read_text())["screen19"]
    b = tsv(a.postscan / "estimates/private.tsv").set_index(
        "subject", verify_integrity=True
    )
    check(
        len(b) == len(roster) == 19
        and set(b.index) == set(roster)
        and b.ict_first.dtype == bool
        and b.ict_first.sum() == 8,
        "Screen or order",
    )
    b = b.loc[roster]
    np.testing.assert_allclose(b.wtp, b.act_premium - b.ict_premium, atol=1e-10)
    np.testing.assert_allclose(b.wtp, (b.wtp_first + b.wtp_last) / 2, atol=1e-10)
    x = regions(tsv(a.folds), b, tsv(a.reference))
    tables, preds = run(b, x)
    tables["timing"] = list(timing(b, x, a.behavior))
    a.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    (a.output / "aggregate").mkdir()
    b[["ict_first", "wtp", "act_premium", "ict_premium"]].join(x).join(
        preds.add_prefix("held_")
    ).to_csv(a.output / "private.tsv", sep="\t")
    for k, v in tables.items():
        pd.DataFrame(v).to_csv(
            a.output / "aggregate" / (k + ".tsv"), sep="\t", index=False
        )


if __name__ == "__main__":
    main()
