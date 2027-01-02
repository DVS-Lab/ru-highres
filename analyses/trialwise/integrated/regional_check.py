"""Reconcile the sign, sampling and estimator paths, without fitting a selected observer."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
import pandas as pd
from cohorts import groups, frame
from striatum import contrasts, cube
from study import roots, A, ICT, KEYS
from manuscript_stats import tsv
from regional_slopes import controls, indicators
from glm_card import zscore, fit
from pilot import responses
from prepare import js
from summaries import estimate, save


def shape_check(v, ref, other, nu, fb, c, time):
    def resid(y, x):
        return y - x @ (np.linalg.pinv(x) @ y)

    a = zscore(v)
    projection = resid(a, c)
    z = fb @ a
    r = resid(z, np.c_[nu, fb.sum(1), fb @ c, np.ones(len(time))])
    late = np.arange(len(a)) >= 5
    return dict(
        sd=np.std(v),
        r=np.corrcoef(v, ref)[0, 1],
        other_r=np.corrcoef(v, other)[0, 1],
        left=projection @ projection / len(a),
        hrf_energy=r @ r,
        hrf_fraction=r @ r / (z @ z),
        leverage=max(projection**2) / (projection @ projection),
        first5=(a[:5] @ a[:5]) / (a @ a),
        late_r=np.corrcoef(v[late], ref[late])[0, 1],
    )


def worker(job):
    i, s = job
    o, w, _, _ = roots()
    f = w / "cache" / s
    masks = np.load(f / "regions.npz")
    details = {r["key"]: r for r in js(f / "done.json")}
    scores = []
    measures = []
    rng = np.random.default_rng([1902, i])
    recovery = []
    for task, run in KEYS:
        k = f"{task}_{run}"
        data = frame(f, task, run)
        n = len(data)
        with np.load(f / (k + "_fit.npz")) as z:
            x, y = z["x"], z["y"]
        fb = x[:, :n]
        times = details[k]["start"] + np.arange(len(x)) * 2
        decision = responses(times, data.choice_onset, data.choice_duration)
        nu = np.c_[x[:, n:], zscore(decision @ indicators(data.deck))]
        c = controls(data, task)
        v = zscore(np.asarray(data.points if task == A else data.surprise_bits, float))
        z = v - c @ (c.T @ v)
        weight = z / (z @ z)
        design = np.c_[fb.sum(1), fb @ v, nu, fb @ c]
        intercept = np.ones(len(x))
        if task == ICT:
            with np.load(o / f"{i}_observer.npz") as src:
                keep = src["run"] == run
                for col in ["trial", "deck"]:
                    np.testing.assert_array_equal(src[col][keep], data[col])
                candidate = src["surprises"][keep]
                np.testing.assert_allclose(candidate[:, 0], data.surprise_bits)
                np.testing.assert_allclose(src["update"][keep, 2], data.update_bits)
                dispersion = np.sqrt(
                    (
                        src["weights"][:-1][keep]
                        * (-np.log2(src["q_observed"][keep]) - candidate[:, 2:]) ** 2
                    ).sum(1)
                )
                for name, vals in zip(["fixed", "pooled", "mixture"], candidate.T):
                    measures.append(
                        dict(
                            target=name,
                            run=run,
                            dispersion=dispersion.mean(),
                            **shape_check(
                                vals,
                                candidate[:, 0],
                                data.update_bits.to_numpy(),
                                nu,
                                fb,
                                c,
                                times,
                            ),
                        )
                    )
        else:
            measures.append(
                dict(
                    target="points",
                    run=run,
                    **shape_check(v, v, data.expected.to_numpy(), nu, fb, c, times),
                )
            )
        maps = [np.load(f / (k + f"_{j}.npy")) for j in (6, 24)]
        for roi in ("ventral", "dorsal"):
            m = masks[roi]
            signal = y[:, m].mean(1).astype(float)
            b, rho, _, op = fit(design, signal)
            full = np.c_[fb, nu]
            trial = fit(full, signal)[3]
            operators = {
                "ar": op[1],
                "ols": np.linalg.pinv(np.c_[design, intercept])[1],
                "lsa_ols": weight @ np.linalg.pinv(np.c_[full, intercept])[:n],
                "lsa_ar": weight @ trial[:n],
                "lsa_ar_nodeck": weight @ fit(x, signal)[3][:n],
            }
            values = {key: p @ signal for key, p in operators.items()}
            for j, im in zip(["six", "film"], maps):
                values[j] = weight @ im[:, m].mean(1)
            scores.append(dict(subject=s, roi=roi, task=task, run=run, **values))
            # Joint residual phase randomization: identical shifts for the two ROIs.
            resid = signal - np.c_[design, intercept] @ b
            if roi == "ventral":
                angles = rng.uniform(0, 2 * np.pi, (len(signal) // 2 + 1, 256))
                angles[[0, -1]] = 0
            noise = np.fft.irfft(
                np.fft.rfft(resid)[:, None] * np.exp(1j * angles), axis=0
            )
            for key, operator in operators.items():
                np.testing.assert_allclose(operator @ design[:, 1], 1, atol=1e-6)
                recovery.append(
                    dict(
                        subject=s,
                        roi=roi,
                        task=task,
                        run=run,
                        method=key,
                        noise=operator @ noise,
                    )
                )
    return scores, measures, recovery


def main():
    ids = groups()["main"]
    o, w, g, h = roots()
    with ProcessPoolExecutor(6) as pool:
        a, b, c = zip(*pool.map(worker, enumerate(ids)))
    results = pd.DataFrame(sum(a, []))
    results.to_csv(o / "bridge.tsv", sep="\t", index=False)
    checks = pd.DataFrame(sum(b, []))
    save(
        "modulator_qc",
        [
            dict(
                model=k,
                metric=j,
                run=r,
                minimum=v.min(),
                mean=v.mean(),
                maximum=v.max(),
            )
            for (k, r), d in checks.groupby(["target", "run"])
            for j, v in d.drop(columns=["target", "run"]).items()
            if v.notna().all()
        ],
    )
    sims = pd.DataFrame(sum(c, []))
    report = []
    from scipy.stats import t

    for k, d in sims.groupby("method"):
        effects = d.noise.to_numpy()
        err = np.stack(effects).reshape(19, 2, 2, 2, -1)
        val = (err[:, :, :, 0] - err[:, :, :, 1]).mean(2)
        diff = val[:, 0] - val[:, 1]
        se = diff.std(0, ddof=1) / np.sqrt(19)
        for effect in [0, 0.16]:
            sim = diff.mean(0) + effect
            report.append(
                dict(
                    method=k,
                    injected=effect,
                    draws=len(sim),
                    mean=sim.mean(),
                    sd=sim.std(),
                    rate=(abs(sim / se) > t.ppf(0.975, 18)).mean(),
                )
            )
    save("bridge_recovery", report)
    prior = Path(os.environ["PRIOR"])
    historic = tsv(Path(os.environ["STRIATUM"]) / "export/striatum.tsv")
    raw = tsv(prior / "slopes.tsv")
    raw = raw[raw.target == raw.task.map({A: "points", ICT: "expectedness"})]
    estimates = {}
    vectors = {}
    summary = []
    for method in (
        "ar",
        "ols",
        "lsa_ols",
        "lsa_ar",
        "lsa_ar_nodeck",
        "six",
        "film",
        "mean",
        "ar_basic",
        "film_basic",
    ):
        name = method.split("_")[0]
        if method == "mean":
            x = cube(tsv(prior / "cells.tsv").query("spec=='adjusted'"), ids, "mean")
        elif method.endswith("_basic"):
            x = (
                cube(raw.query("spec=='four'"), ids, name)
                * np.array([1, -1])[None, None, :, None]
            )
        else:
            x = cube(results, ids, method)
        original = x * np.array([1, -1])[None, None, :, None]
        if method in ["ar", "film"]:
            old = cube(raw.query("spec=='adjusted'"), ids, method)
            np.testing.assert_allclose(original, old, atol=1e-8)
        for j, label in enumerate(["first", "second", "both", "change"]):
            z = [x[..., 0], x[..., 1], x.mean(-1), x[..., 1] - x[..., 0]][j]
            cc = contrasts(z)
            if method != "mean":
                v = contrasts(z * np.array([1, -1]))
                np.testing.assert_allclose(
                    cc["interaction"], 2 * v["average_gap"], atol=1e-10
                )
                cc["expectedness_interaction"] = v["interaction"]
            if method in ("ar", "film") and j < 3:
                ref = historic.query(
                    "sample=='main' and method==@method and run==@label and contrast=='average_gap'"
                ).iloc[0]
                y = estimate(cc["interaction"], flip=True)
                for term in ["mean", "low", "high", "p", "t", "exact", "above"]:
                    np.testing.assert_allclose(
                        y[term],
                        (2 if term in ["mean", "low", "high"] else 1) * ref[term],
                        atol=1e-8,
                    )
            for code, data in cc.items():
                if code != "interaction" and (
                    j == 3 or method not in ("ar", "film", "mean")
                ):
                    continue
                summary.append(
                    dict(
                        method=method,
                        pair=label,
                        term=code,
                        **estimate(data, flip=True),
                    )
                )
                vectors[method, label, code] = data
            if j == 2:
                estimates[method] = cc["interaction"]
    for label in ("both", "first", "second", "change"):
        delta = (
            vectors["film", label, "interaction"] - vectors["ar", label, "interaction"]
        )
        summary.append(
            dict(
                method="film-ar",
                pair=label,
                term="interaction",
                **estimate(delta, flip=True),
            )
        )
    save("regional", summary)
    np.savez(o / "paired.npz", **estimates)
    save(
        "paired_distribution",
        [
            dict(method=k, quantile=q, value=np.quantile(v, q))
            for k, v in estimates.items()
            for q in [0.05, 0.25, 0.5, 0.75, 0.95]
        ],
    )
    print("All paired checks complete")


if __name__ == "__main__":
    main()
