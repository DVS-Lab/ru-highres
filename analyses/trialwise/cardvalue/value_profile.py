"""Regional outcome increments, opposite-run prediction and stability."""

import numpy as np
import pandas as pd
from value_data import CARD, W, MONEY, OUT, estimate, slopes, save, adjust_family, SEED
from cohorts import groups
from glm_card import fit
from localizer import monetary
from study import put
from manuscript_stats import tsv


def components(x):
    loss, n, g = x
    a, b, v, h = g - n, n - loss, (g - loss) / 2, (g + loss) / 2 - n
    np.testing.assert_allclose(a + b, 2 * v, atol=1e-10)
    np.testing.assert_allclose(a - b, 2 * h, atol=1e-10)
    return dict(
        loss=loss,
        neutral=n,
        gain=g,
        A=a,
        B=b,
        V=v,
        H=h,
        GL=g - loss,
        dollars_check=h - v / 3,
    )


def profile(x):
    z = x - x.mean(1, keepdims=True)
    out = {"flat": np.mean(z * z)}
    for name, vals in {
        "signed": [-1, 0, 1],
        "salience": [1, 0, 1],
        "dollars": [-0.5, 0, 1],
        "absolute": [0.5, 0, 1],
    }.items():
        u = np.array(vals) - np.mean(vals)
        beta = z @ u / (u @ u)
        out[name] = np.mean((z - beta[::-1, None] * u) ** 2)
        out[name + "_slope"] = beta.mean()
        out[name + "_vs_flat"] = out[name] - out["flat"]
    out["error_difference"] = out["salience"] - out["signed"]
    return out


def correlations(x):
    rng = np.random.default_rng(SEED)
    n = len(x["A"])
    if any(a.shape != (n, 2) for a in x.values()):
        raise ValueError("Expected two runs for the same people")
    idx = rng.integers(n, size=(5000, n))
    loo = np.array([np.delete(np.arange(n), i) for i in range(n)])

    def corr(a, b, k):
        left, right = a[k], b[k]
        left = left - left.mean(-1, keepdims=True)
        right = right - right.mean(-1, keepdims=True)
        return np.sum(left * right, -1) / np.sqrt(
            np.sum(left**2, -1) * np.sum(right**2, -1)
        )

    def pack(k):
        m = {t: a.mean(1) for t, a in x.items()}
        d = {t + "_stability": corr(a[:, 0], a[:, 1], k) for t, a in x.items()}
        for t in ("points", "expectedness", "update", "programmed"):
            for step in ("A", "B"):
                d[step + "_" + t] = corr(m[step], m[t], k)
            d["A_minus_B_" + t] = d["A_" + t] - d["B_" + t]
            if t != "points":
                for step in ("A", "B"):
                    d[step + "_points_minus_" + t] = (
                        d[step + "_points"] - d[step + "_" + t]
                    )
        return d

    data = pack(np.arange(n))
    boots, omit = pack(idx), pack(loo)
    for name, v in data.items():
        a, b = np.nanquantile(boots[name], [0.025, 0.975])
        yield dict(
            term=name,
            n=n,
            estimate=v,
            low=a,
            high=b,
            loo_min=min(omit[name]),
            loo_max=max(omit[name]),
        )


def main():
    rows = []
    cards = tsv(OUT / "cards.tsv")
    prior = tsv(MONEY / "monetary.tsv").set_index(["subject", "run", "roi"])
    ids = groups()["paired"]
    for s in ids:
        grid = np.load(W / "cache" / s / "regions.npz")
        maps = []
        for j in (1, 2):
            d = cards[(cards.subject == s) & (cards.run == j)]
            with np.load(CARD / "people" / s / f"card_{j}.npz") as ar:
                y = ar["y"]
                masks = {k: grid[k][ar["shared"]] for k in ("ventral", "dorsal")}
                plain, adj, m, design = monetary(d, ar["x"], ar["start"], y, masks)
                maps.append(m)
                for roi, mask in masks.items():
                    for spec, matrix, ref in [
                        ("adjusted", design, adj),
                        ("prior", design[:, :-2], plain),
                    ]:
                        b = fit(matrix, y[:, mask].mean(1).astype(float))[0][:3]
                        r = components(b)
                        np.testing.assert_allclose(
                            [ref[roi], r["GL"]], prior.loc[(s, j, roi), spec], atol=1e-6
                        )
                        rows.append(dict(subject=s, roi=roi, spec=spec, run=j, **r))
        corr = np.corrcoef(maps)[0, 1]
        for r in rows[-8:]:
            if r["roi"] == "ventral" and r["spec"] == "adjusted":
                r["map_r"] = corr
    d = pd.DataFrame(rows)
    save("profile_people", d)
    report = []
    errors = []
    for spec, z in d.groupby("spec"):
        for roi in ["ventral", "dorsal", "VS-DS"]:

            def matrix(region):
                return (
                    z[z.roi == region]
                    .set_index(["subject", "run"])
                    .drop(columns=["spec", "roi"])
                    .sort_index()
                )

            m = matrix(roi) if roi != "VS-DS" else matrix("ventral") - matrix("dorsal")
            for j in (0, 1, 2):
                a = m.xs(j, level="run") if j else m.groupby("subject").mean()
                for term in a.dropna(axis=1):
                    report.append(
                        dict(roi=roi, spec=spec, run=j, term=term, **estimate(a[term]))
                    )
            if roi != "VS-DS":
                e = pd.DataFrame(
                    [profile(m.loc[s, ["loss", "neutral", "gain"]].values) for s in ids]
                )
                for term in e:
                    errors.append(
                        dict(roi=roi, spec=spec, term=term, **estimate(e[term]))
                    )
    out = pd.DataFrame(report)
    adjust_family(
        out,
        (out.roi == "ventral")
        & (out.spec == "adjusted")
        & (out.run == 0)
        & out.term.isin(["A", "B", "H"]),
        "increments",
        "p",
    )
    a = d[(d.spec == "adjusted") & (d.roi == "ventral")]
    x = {
        k: a.pivot(index="subject", columns="run", values=k).loc[ids].values
        for k in ["A", "B"]
    }
    for term, v in slopes().groupby("target"):
        x[term] = v.pivot(index="subject", columns="run", values="ar").loc[ids].values
    for k in ("points", "expectedness", "programmed", "update"):
        out.loc[len(out)] = dict(
            roi="ventral", spec="main_task", run=0, term=k, **estimate(x[k].mean(1))
        )
    out.loc[len(out)] = dict(
        roi="ventral",
        spec="main_task",
        run=0,
        term="points-E",
        **estimate((x["points"] - x["expectedness"]).mean(1)),
    )
    put("regional_profile", out)
    put("prediction_error", errors)
    put("regional_stability", list(correlations(x)))
    print("Regional checks passed", len(d))


if __name__ == "__main__":
    main()
