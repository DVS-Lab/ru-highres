"""Change the event clock, not the task, acquisition, or choice of voxels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from gap_stage import paths
from prepare import js
from pilot import responses
from feedback import read_run
from recovery import fixed_gls
from transfer import centered, folds, targets_for, KEYS
from manuscript_stats import tsv
from study import put, infer


def calc(s):
    o, _, _, _, w = paths()
    f = w / "cache" / s
    c = tsv(o / "clocks.tsv")
    grid = np.load(f / "regions.npz")
    src = list(js(f / "sources.json"))
    meta = js(f / "done.json")
    records = []
    for roi in ["ventral", "anterior"]:
        patterns = {k: {} for k in ["film", "nominal", "stamp"]}
        labs = {}
        for task, i in KEYS:
            key = f"{task}_{i}"
            d = tsv(f / (key + ".tsv"))
            labs[task, i] = targets_for(d, task)[0]
            name = f"{s}_task-{task}_run-{i:02}_bold.json"
            (p,) = [Path(a) for a in src if a.endswith(name)]
            allrows = pd.DataFrame(
                read_run(p.with_name(name.replace("bold.json", "events.tsv")), task, i)
            )
            m = allrows[allrows.outcome.isna()]
            (row,) = [r for r in meta if r["key"] == key]
            tr = c.loc[(c.subject == s) & (c.scan == row["scan"]), "dt"].item()
            ar = np.load(f / (key + "_fit.npz"))
            y = ar["y"][:, grid[roi]].astype(float)
            x = ar["x"]
            patterns["film"][task, i] = centered(
                np.load(f / (key + "_24.npy"))[:, grid[roi]]
            )[None]
            for clock, step in [("nominal", 2.0), ("stamp", tr)]:
                t = np.arange(len(x)) * step + row["start"]
                v = np.column_stack(
                    [
                        responses(t, d.onset, d.duration),
                        *[
                            responses(t, a.choice_onset, a.choice_duration).sum(1)
                            for a in [d, m]
                            if len(a)
                        ],
                    ]
                )
                v -= v.mean(0)
                v[:, len(d) :] /= v[:, len(d) :].std(0)
                if clock == "nominal":
                    np.testing.assert_allclose(x[:, : v.shape[1]], v, atol=1e-5)
                design = np.column_stack([v, x[:, v.shape[1] :]])
                op = fixed_gls(design, y)[0]
                patterns[clock][task, i] = centered(op[: len(d)] @ y)[None]
        for clock, x in patterns.items():
            p, u = folds(x, labs)[0].mean(0)[:2]
            records.append(dict(subject=s, roi=roi, clock=clock, P=p, U=u, diff=p - u))
    return records


def main():
    o, _, _, _, w = paths()
    with ProcessPoolExecutor(6) as pool:
        d = pd.DataFrame(sum(pool.map(calc, js(w / "groups.json")["screen19"]), []))
    d.to_csv(o / "main.tsv", sep="\t", index=False)
    rows = []
    for k in ["P", "U", "diff"]:
        a = d.pivot(index="subject", columns=["roi", "clock"], values=k)
        for roi, v in [
            ("VS", a.ventral),
            ("AH", a.anterior),
            ("VS-AH", a.ventral - a.anterior),
        ]:
            for method in ["film", "nominal", "stamp", "change"]:
                obs = v[method] if method != "change" else v.stamp - v.nominal
                rows.append(dict(roi=roi, target=k, clock=method, **infer(obs)))
    put("main_clock", rows)
    print(
        pd.DataFrame(rows).query("roi=='VS-AH' and target=='diff'")[
            ["clock", "mean", "low", "high", "above"]
        ]
    )


if __name__ == "__main__":
    main()
