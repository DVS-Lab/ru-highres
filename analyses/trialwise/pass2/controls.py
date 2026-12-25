"""Challenge explanations based on task order, nuisance, fold pairing, and ROI means."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd

from feedback import check
from information_levels import add_frequency
from manuscript_stats import tsv, interval
from prepare import digest, js
from transfer import (
    A,
    ICT,
    KEYS,
    REGS,
    centered,
    folds,
    summaries,
    targets_for,
    contrasts,
)

W, H, N = [Path(os.environ[k]) for k in ("W", "H", "N")]
groups = js(W / "groups.json")


def metadata():
    rows = []
    files = []
    for s in groups["all21"]:
        root = H / "converted" / s
        locations = []
        if (root / "manifest.json").is_file():
            locations = [
                (root / a["image"]).parent
                for a in js(root / "manifest.json")
                if a["role"] == "func" and any(k in a["stem"] for k in [A, ICT])
            ]
        if len(locations) < 4:
            recovery = H / "audit/recovery-v1"
            locations += list(
                recovery.glob(
                    (s.replace("-", "") + "-s[789]" if not locations else "s11")
                )
            )
            if len(locations) == 3 and not root.exists():
                locations += list(recovery.glob(s.replace("-", "") + "-s10"))
        check(len(locations) == 4, "Check raw series")
        for d in locations:
            f = d / "series.json"
            data = js(f)
            check(
                data["RepetitionTime"] == 2 and data["EchoTime"] == 0.028,
                "Wrong sequence",
            )
            files.append(f)
            row = dict(group="screen19" if s in groups["screen19"] else "other")
            for k in [
                "ReceiveCoilName",
                "CoilString",
                "MatrixCoilMode",
                "ParallelReductionFactorInPlane",
                "SliceThickness",
            ]:
                row[k] = str(data.get(k, "missing"))
            rows.append(row)
    check(len(set(files)) == 84, "Duplicate series")
    pd.DataFrame(rows).value_counts().reset_index(name="runs").to_csv(
        W / "export/coil.tsv", sep="\t", index=False
    )
    hashes = []
    for name, batch in [
        ("source_series", files),
        ("counter_designs", list((W / "counter").glob("*/weights*.npz"))),
        ("film_residual_digests", list((W / "reward").glob("*.hash"))),
    ]:
        path = W / (name + ".sha256")
        path.write_text("".join(f"{digest(f)}  {f}\n" for f in sorted(batch)))
        hashes.append(dict(source=name, files=len(batch), hash=digest(path)))
    pd.DataFrame(hashes).to_csv(W / "export/added_hashes.tsv", sep="\t", index=False)


def person(s):
    folder = W / "cache" / s
    grid = np.load(folder / "regions.npz")
    maps = {k: np.load(folder / f"{k[0]}_{k[1]}_24.npy") for k in KEYS}
    labels = {m: {} for m in ["full", "minimal", "timing", "mean_only"]}
    scans = {}
    evidence = []
    for key in KEYS:
        t, i = key
        df = tsv(folder / f"{t}_{i}.tsv")
        scans[key] = df.scan.iloc[0]
        (y, q), _ = targets_for(df, t)
        labels["full"][key] = labels["mean_only"][key] = (y[:, :2], q[:2])
        if t == ICT:
            df = add_frequency(df)
            resp = df[["programmed", "shift_pp"]].to_numpy()
            evidence.append(
                dict(
                    subject=s,
                    run=i,
                    observer_bits=np.log2(df.p_prior / 0.25).mean(),
                    schedule_bits=np.log2(df.programmed / 0.25).mean(),
                )
            )
        else:
            resp = df.points.to_numpy()[:, None]
        time = df.trial.to_numpy() / 40
        for mode, cols in [("minimal", []), ("timing", [time, time**2, df.fd, df.rt])]:
            a = np.column_stack([np.ones(len(df)), *cols])
            p = np.eye(len(a)) - a @ np.linalg.pinv(a)
            z = p @ resp
            labels[mode][key] = (
                z / np.linalg.norm(z, axis=0),
                np.stack([p] * resp.shape[1]),
            )
    result = []
    lag = np.array(
        [
            abs(scans[t, i] - scans[u, j])
            for t, u in [(A, ICT), (ICT, A)]
            for i in (1, 2)
            for j in (1, 2)
        ]
    )
    for roi in REGS:
        x = {k: m[:, grid[roi]][None] for k, m in maps.items()}
        for mode, labs in labels.items():
            data = {
                k: v.mean(-1, keepdims=True) if mode == "mean_only" else centered(v)
                for k, v in x.items()
            }
            z = folds(data, labs)
            specs = {mode: summaries(z)[0, -1]}
            if mode == "full":
                for name, which in [
                    ("lag1", lag == 1),
                    ("lag3", lag == 3),
                    ("early_late", np.tile([False, True, True, False], 2)),
                    ("early_early", np.tile([True, False, False, False], 2)),
                    ("late_late", np.tile([False, False, False, True], 2)),
                ]:
                    specs[name] = z[0, which].mean(0)
            for name, (p, u) in specs.items():
                result.append(
                    dict(
                        subject=s,
                        roi=roi,
                        spec=name,
                        P=p,
                        U=u,
                        T=p - u,
                        first=int(scans[A, 1] == 1),
                    )
                )
    return result, evidence


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(person, groups["screen19"]))
    d = pd.DataFrame(x for r, e in results for x in r)
    ref = tsv(W / "transfer.tsv")
    keys = ["subject", "roi"]
    prev = ref[
        (ref.spec == "primary")
        & (ref.direction == "both")
        & (ref.model == 24)
        & ref.subject.isin(groups["screen19"])
    ]
    a, b = [
        v.set_index(keys, verify_integrity=True).sort_index()
        for v in [d[d.spec == "full"], prev]
    ]
    check(a.index.equals(b.index), "Transfer keys")
    np.testing.assert_allclose(a[["P", "U", "T"]], b[["P", "U", "T"]], atol=1e-8)
    d.to_csv(W / "challenges.tsv", sep="\t", index=False)
    rows = []
    for spec, g in d.groupby("spec"):
        subsets = {spec: g}
        if spec == "full":
            subsets.update(ACT_first=g[g["first"] == 1], ICT_first=g[g["first"] == 0])
        for key, u in subsets.items():
            for k in ["P", "U", "T"]:
                w = contrasts(u.pivot(index="subject", columns="roi", values=k))
                for roi, x in w.items():
                    rows.append(dict(spec=key, metric=k, roi=roi, **interval(x)))
    pd.DataFrame(rows).to_csv(W / "export/challenges.tsv", sep="\t", index=False)
    changes = []
    for k in ["P", "U", "T"]:
        specs = {
            name: contrasts(g.pivot(index="subject", columns="roi", values=k))
            for name, g in d.groupby("spec")
        }
        for roi in ("ventral-anterior", "str-hip", "ventral-dorsal"):
            for u, v in [
                ("full", "mean_only"),
                ("full", "timing"),
                ("full", "minimal"),
                ("lag1", "lag3"),
                ("early_early", "late_late"),
                ("full", "early_late"),
            ]:
                diff = specs[u][roi] - specs[v][roi]
                changes.append(
                    dict(metric=k, roi=roi, left=u, right=v, **interval(diff))
                )
            for name, select in [
                ("six", ref.model == 6),
                ("matching", ref.spec == "matched"),
            ]:
                which = (
                    select
                    & ref.subject.isin(groups["screen19"])
                    & (ref.direction == "both")
                )
                which &= (ref.spec == "primary") if name == "six" else (ref.model == 24)
                w = contrasts(
                    ref[which].pivot(index="subject", columns="roi", values=k)
                )
                changes.append(
                    dict(
                        metric=k,
                        roi=roi,
                        left="full",
                        right=name,
                        **interval(specs["full"][roi] - w[roi]),
                    )
                )
    pd.DataFrame(changes).to_csv(W / "export/changes.tsv", sep="\t", index=False)
    e = pd.DataFrame(x for r, v in results for x in v)
    rows = []
    for k in ["observer_bits", "schedule_bits"]:
        w = e.pivot(index="subject", columns="run", values=k)
        for label, x in [("run1", w[1]), ("run2", w[2]), ("change", w[2] - w[1])]:
            rows.append(dict(metric=k, contrast=label, **interval(x)))
    pd.DataFrame(rows).to_csv(W / "export/forecast.tsv", sep="\t", index=False)
    metadata()
