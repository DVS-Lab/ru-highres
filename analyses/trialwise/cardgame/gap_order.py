"""Pair the two source runs on identical voxels and check actual event columns."""

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
import pandas as pd
from gap_stage import paths
from gap_compare import compare
from gap_estimate import events_at, standardize
from archived_design import vest
from prepare import js
from manuscript_stats import tsv
from study import put, infer


def design_check(s):
    _, _, g, rec, _ = paths()
    solo = s == os.environ["SUB"]
    base = rec if solo else g
    for i in [1] if solo else [1, 2]:
        lab = tsv(base / "labels" / f"{s}_{i}.tsv")
        start = js(
            base
            / "jobs"
            / s
            / "derivatives"
            / s
            / "func"
            / f"{s}_task-card_run-{i:02}_space-T1w_desc-preproc_bold.json"
        )["StartTime"]
        design = vest(base / "film24" / s / f"card_{i}.feat/design.mat")
        v = events_at(lab, np.arange(272), 2.0, start)
        v -= v.mean(0)
        n = lab.outcome.count()
        v[:, n:] = standardize(v[:, n:])
        np.testing.assert_allclose(design[:, : v.shape[1]], v, atol=1e-5)


def person(s):
    rows = []
    for restricted in [False, True]:
        for i in [1, 2]:
            for row in compare(s, False, restricted=restricted, single_source=i):
                m = row["method"]
                if m not in ["full_nominal", "full_stamp", "film"] or (
                    restricted and m == "film"
                ):
                    continue
                rows.append(
                    dict(
                        row,
                        run=i,
                        estimator="film"
                        if m == "film"
                        else ("reml" if restricted else "adjacent"),
                    )
                )
    return rows


def main():
    o, prev, *_ = paths()
    ids = js(prev / "eligible.json")
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(design_check, ids + [os.environ["SUB"]]))
        print("Confirmed card event regressors", len(ids) * 2 + 1, flush=True)
        d = pd.DataFrame(sum(pool.map(person, ids), []))
    d.to_csv(o / "order_scores.tsv", index=False, sep="\t")
    rows = []
    for (est, m, r), q in d.groupby(["estimator", "method", "roi"]):
        for metric in ("act", "ict", "transfer"):
            z = q.pivot(index="subject", columns="run", values=metric)
            for label, v in [
                ("first", z[1]),
                ("second", z[2]),
                ("change", z[2] - z[1]),
            ]:
                rows.append(
                    dict(
                        estimator=est,
                        method=m,
                        roi=r,
                        metric=metric,
                        source=label,
                        **infer(v),
                    )
                )
    put("order", rows)


if __name__ == "__main__":
    main()
