"""Out-of-person comparison of candidate explanations of adjusted trial readouts."""

import numpy as np
import pandas as pd
from bridge import FOCAL
from deck_data import RUNS, inputs, jackknife, publish, response, run_jobs
from feedback import check
from manuscript_stats import holm
from meaning import NAMES, residual_cells
from searchlight import predict
from transfer import ICT, unit

JOINT = ("prior", "surprise", "KL", "utility")
SINGLE = (
    "programmed",
    "prior",
    "reset",
    "surprise",
    "relative",
    "KL",
    "shift",
    "utility",
    "recent",
    "Z",
)
TESTS = [("prior", x) for x in ("programmed", "reset", "surprise", "recent")] + [
    ("joint", "prior"),
    *(("joint", "drop_" + k) for k in JOINT),
]


def reset_forecast(df):
    counts = np.ones((3, 4))
    forecast = []
    for row in df.itertuples():
        d, k = int(row.deck) - 1, "DKXZ".index(row.outcome)
        forecast.append(counts[d, k] / counts[d].sum())
        counts[d, k] += 1
    return np.array(forecast)


def person(folder):
    events, labs, images = inputs(folder, FOCAL)
    records = {}
    for j in RUNS:
        df = events[ICT, j]
        y, q = labs[ICT, j]
        p = q[0]
        base = dict(zip(NAMES, y.T, strict=True))
        reset = unit(p @ reset_forecast(df))
        if j == 1:
            np.testing.assert_allclose(reset, base["prior"], atol=1e-8)
        x = np.column_stack(
            [
                base["probability"],
                base["prior"],
                reset,
                -base["log_prior"],
                base["relative"],
                -base["negative_KL"],
                -base["negative_shift"],
                base["utility_change"],
                base["recent"],
                base["Z"],
            ]
        )
        outcomes = response(images, labs, j)
        # Second benchmark uses only the other letter run for training.
        within = []
        for r in FOCAL:
            src = images[r][ICT, 3 - j]
            pred = predict(
                src,
                images[r][ICT, j],
                labs[ICT, 3 - j][0][:, :1],
                np.array([src.shape[-1]]),
            )
            within.append(unit(p @ pred[0, :, 0]))
        outcomes["within_P"] = (within[0] + within[1]) / 2
        for spec, a in (("adjusted", p), ("cell", residual_cells(p, df))):
            for roi, b in outcomes.items():
                z = np.column_stack([a @ x, a @ b])
                if spec == "cell":
                    np.testing.assert_allclose(z[:, 0], 0.0, atol=1e-8)
                    z[:, 0] = 0.0
                # Unit trial targets give each run equal scale. Do not rescale test responses.
                records[spec, roi, j] = z.T @ z
    return records


def predict_gain(g, cols):
    """Train from per-person mean run Grams. Last column is the dependent variable."""
    total = g.sum(axis=0)
    n = len(g)
    train = (total - g) / (n - 1)
    lhs = train[:, cols][:, :, cols]
    rhs = train[:, cols, -1]
    # Fixed small ridge on unit-scale columns. No validation-based tuning.
    coefs = np.linalg.solve(lhs + 0.01 * np.eye(len(cols)), rhs[..., None])[..., 0]
    gains = 2 * np.sum(coefs * g[:, cols, -1], axis=1) - np.einsum(
        "bi,bij,bj->b", coefs, g[:, cols][:, :, cols], coefs
    )
    return gains, g[:, -1, -1], coefs


def compare(g):
    indices = np.arange(len(g))
    groups = {k: [k] for k in SINGLE}
    groups["joint"] = JOINT
    for k in JOINT:
        groups["drop_" + k] = [m for m in JOINT if m != k]
    scores, terms = {}, {}
    for name, variables in groups.items():
        cols = [SINGLE.index(k) for k in variables]
        fits = [predict_gain(g[indices != i], cols) for i in range(-1, len(g))]
        scores[name] = np.array([s.sum() / v.sum() for s, v, c in fits])
        terms[name] = fits[0][2].mean(axis=0)
    return scores, terms


def main():
    out, data = run_jobs(person)
    rows, diffs = [], []
    for spec in ("adjusted", "cell"):
        for roi in ("difference", "VS", "AH", "within_P"):
            grams = np.stack([[v[spec, roi, j] for j in RUNS] for v in data])
            scores, coefs = compare(grams.mean(axis=1))
            for k, x in scores.items():
                if spec == "cell" and k in ("programmed", "Z"):
                    continue
                rows.append(
                    dict(
                        spec=spec,
                        roi=roi,
                        model=k,
                        coef=coefs[k][0] if k in SINGLE else np.nan,
                        **jackknife(x),
                    )
                )
            for a, b in TESTS:
                if spec == "cell" and b == "programmed":
                    continue
                diffs.append(
                    dict(
                        spec=spec,
                        roi=roi,
                        left=a,
                        right=b,
                        **jackknife(scores[a] - scores[b]),
                    )
                )
    tab = pd.DataFrame(diffs)
    check(len(tab) == 68, "Model comparison grid")
    tab["holm"] = tab.groupby(["spec", "roi"]).p.transform(lambda p: holm(p.to_numpy()))
    publish(out, "models", rows)
    publish(out, "model_pairs", tab)


if __name__ == "__main__":
    main()
