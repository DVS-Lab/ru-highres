"""Person-level change diagnostics. These are not mediation estimates."""

import numpy as np
from scipy.stats import pearsonr, spearmanr, t
from manuscript_stats import tsv
from feedback import check
from source_order import setup
from study import infer, put


def adjusted(y, x):
    """Intercept at no change; the order indicator is centered at equal balance."""
    design = np.column_stack([np.ones(len(y)), x])
    check(np.linalg.matrix_rank(design) == design.shape[1], "Rank loss")
    op = np.linalg.pinv(design)
    coef = op @ y
    resid = y - design @ coef
    df = len(y) - len(coef)
    h = np.diag(design @ op)
    check(h.max() < 1 - 1e-8, "Singleton covariate")
    se = np.sqrt(np.sum((op[0] * resid / (1 - h)) ** 2))
    half = t.ppf(0.975, df) * se
    return dict(
        n=len(y),
        estimate=coef[0],
        hc3_low=coef[0] - half,
        hc3_high=coef[0] + half,
        max_leverage=h.max(),
        slope=coef[-1],
    )


def main():
    o, prev, _, _, _, ids = setup()
    z = tsv(o / "paired.tsv").set_index("subject").loc[ids]
    q = tsv(o / "quality.tsv")
    motion = tsv(o / "motion_scores.tsv")
    halves = tsv(o / "time_scores.tsv")
    glm = tsv(prev / "betas.tsv").query("task=='card' and roi=='ventral'")
    q = q.merge(
        glm.pivot(index=["subject", "run"], columns="term", values="value")[
            ["gain-loss", "mean", "sign_film"]
        ]
        .add_prefix("glm_")
        .reset_index(),
        on=["subject", "run"],
        validate="many_to_one",
    )
    rows = []
    fits = []
    changes = {}
    for col in q.columns[3:]:
        base = (
            q.query("part=='all'")
            .pivot(index="subject", columns="run", values=col)
            .loc[ids]
        )
        x = (base[2] - base[1]).values
        check(np.isfinite(x).all(), "Invalid measure")
        changes[col] = x
        rows.append(
            dict(metric=col, run1=base[1].mean(), run2=base[2].mean(), **infer(x))
        )
        for target in ("act", "ict", "contrast"):
            y = z[target].to_numpy()
            fit = adjusted(y, x)
            fits.append(
                dict(
                    outcome=target,
                    predictor=col,
                    r=pearsonr(x, y).statistic,
                    spearman=spearmanr(x, y).statistic,
                    **fit,
                )
            )
    for target in ("act", "ict", "contrast"):
        y = z[target].values
        for label, cols in [
            ("order_FD", [z.act_first - 0.5, changes["fd"]]),
            ("order_FD_signed", [z.act_first - 0.5, changes["fd"], changes["signed"]]),
        ]:
            fits.append(
                dict(
                    outcome=target,
                    predictor=label,
                    **adjusted(y, np.column_stack(cols)),
                )
            )
    put("run_metrics", rows)
    put("change_models", fits)
    rows = []
    for col in [
        "gain",
        "loss",
        "neutral",
        "signed",
        "unsigned",
        "average",
        "rt",
        "trial_fd",
    ]:
        f = q.pivot(index="subject", columns=["run", "part"], values=col).loc[ids]
        a = f[1, "late"] - f[1, "early"]
        b = f[2, "late"] - f[2, "early"]
        for tag, v in [
            ("first", a),
            ("second", b),
            ("average", (a + b) / 2),
            ("interaction", b - a),
        ]:
            rows.append(dict(metric=col, run=tag, **infer(v)))
    for k in ["first", "second", "contrast", "act", "ict"]:
        f = halves.pivot(index="subject", columns="method", values=k).loc[ids]
        for tag in ["", "matched_"]:
            rows.append(
                dict(
                    metric=tag + "transfer_" + k,
                    run="late_minus_early",
                    **infer(f[tag + "late"] - f[tag + "early"]),
                )
            )
    f = halves.pivot(index="subject", columns="method", values=["first", "second"]).loc[
        ids
    ]
    for tag in ["", "matched_"]:
        a = f["first", tag + "late"] - f["first", tag + "early"]
        b = f["second", tag + "late"] - f["second", tag + "early"]
        rows.append(dict(metric=tag + "transfer", run="average", **infer((a + b) / 2)))
        rows.append(
            dict(
                metric=tag + "transfer",
                run="boundary",
                **infer(f["second", tag + "early"] - f["first", tag + "late"]),
            )
        )
    put("within_run", rows)
    rows = []
    for name, d in [("motion", motion), ("time", halves)]:
        for key, v in d.groupby("method"):
            for metric in ["act", "ict", "contrast"]:
                a = v.set_index("subject").loc[ids, metric] - z[metric]
                if key == "base":
                    np.testing.assert_allclose(a, 0.0, atol=1e-7)
                else:
                    rows.append(
                        dict(family=name, method=key, metric=metric, **infer(a))
                    )
    put("paired_sensitivity", rows)
    print("All paired adjustments complete")


if __name__ == "__main__":
    main()
