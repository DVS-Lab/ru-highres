"""Conditional signal-recovery checks on actual schedules; not group inference."""

import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from gap_stage import paths
from gap_estimate import events_at, whiten, gls
from manuscript_stats import tsv
from prepare import js
from study import put
from feedback import check


def simulate(args):
    index, s, i = args
    o, prev, g, rec, w = paths()
    base = rec if s == os.environ["SUB"] else g
    ev = tsv(base / "labels" / f"{s}_{i}.tsv")
    z = ev.dropna(subset=["outcome"])
    y = z.outcome.values - 2
    n = len(y)
    ix = np.arange(272)
    time = events_at(ev, ix, 2.0, 0.97)
    # A fixed empirical nuisance design preserves the known generating model.
    original = tsv(base / "film24" / s / f"card_{i}.feat/columns.tsv")
    extra = original.loc[
        :,
        ~original.columns.str.startswith(
            ("outcome", "motion_outlier", "non_steady", "decisions", "misses")
        ),
    ]
    a = np.column_stack([time, extra, np.ones(len(ix))])
    rng = np.random.default_rng(265500 + index)
    noise = rng.normal(size=(len(ix), 512))
    rho = 0.35
    for k in range(1, len(noise)):
        noise[k] = rho * noise[k - 1] + np.sqrt(1 - rho**2) * noise[k]
    gain = (y == 1) / sum(y == 1) - (y == -1) / sum(y == -1)
    signal = time[:, :n] @ (y * 0.35)
    obs = []
    for mode, j in [("full", 0), ("gap1", 1), ("gap2", 2)]:
        selected = ix if not j else tsv(o / "raw" / str(j) / "frames.tsv").frame.values
        x = whiten(a[selected], rho, selected)
        check(np.linalg.matrix_rank(x) == x.shape[1], "Unidentified synthetic contrast")
        wgt = gain @ np.linalg.pinv(x)[:n]
        errors = wgt @ whiten(noise[selected], rho, selected)
        expected = wgt @ whiten(signal[selected, None], rho, selected).ravel()
        naive = events_at(ev, np.arange(len(selected)), 2.0, 0.97)
        wrong = np.column_stack([naive, a[selected, time.shape[1] :]])
        bad_rank = int(np.linalg.matrix_rank(wrong) < wrong.shape[1])
        estimates, detail = gls(
            noise[selected] + signal[selected, None], a[selected, :-1], selected, n
        )
        fitted = gain @ estimates
        alt, params = gls(
            noise[selected] + signal[selected, None],
            a[selected, :-1],
            selected,
            n,
            True,
        )
        corrected = gain @ alt
        obs.append(
            dict(
                subject=s,
                mode=mode,
                expected=expected,
                planted=expected + errors.mean(),
                null=errors.mean(),
                noise_sd=errors.std(),
                predicted=np.linalg.norm(wgt),
                compressed_rank_failure=bad_rank,
                feasible=fitted.mean(),
                feasible_null=fitted.mean() - 0.7,
                feasible_sd=fitted.std(),
                rho=detail["rho"],
                corrected=corrected.mean(),
                corrected_sd=corrected.std(),
                restricted_rho=params["rho"],
            )
        )
    return obs


if __name__ == "__main__":
    o, prev, *_ = paths()
    jobs = [(s, i) for s in js(prev / "eligible.json") for i in [1, 2]] + [
        (os.environ["SUB"], 1)
    ]
    with ProcessPoolExecutor(4) as pool:
        t = pd.DataFrame(
            sum(pool.map(simulate, [(j, *v) for j, v in enumerate(jobs)]), [])
        )
    z = t.groupby(["subject", "mode"]).mean().groupby("mode").mean().reset_index()
    put("simulation", z)
    print(z.to_string(index=False))
