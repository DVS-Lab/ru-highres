"""Aggregate cohort, image, fold and behavioral provenance. Individual manifests stay on host."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, pearsonr

from feedback import check
from information_levels import add_frequency
from manuscript_stats import interval, tsv
from prepare import digest, js
from transfer import KEYS, ROIS, contrasts

H, B, V, E, N, F, W, A = [Path(os.environ[k]) for k in "H B V E N F W A".split()]
out = W / "export"
groups = js(W / "groups.json")


def store(name, rows):
    pd.DataFrame(rows).to_csv(out / f"{name}.tsv", index=False, sep="\t")


def summary(dataset, fields):
    return [
        dict(
            metric=k,
            minimum=dataset[k].min(),
            median=dataset[k].median(),
            mean=dataset[k].mean(),
            maximum=dataset[k].max(),
            n=len(dataset),
        )
        for k in fields
    ]


def check_events(events):
    actual = tsv(N / "study19/events.tsv")
    events = events.copy()
    events["person"] = events.subject
    keys = ["person", "task", "run", "trial"]
    e = events.set_index(keys, verify_integrity=True).sort_index()
    a = actual.set_index(keys, verify_integrity=True).sort_index()
    d = e[e.subject.isin(groups["screen19"])].dropna(subset=["stay_next"])
    check(d.index.equals(a.index), "Adjacent support")
    np.testing.assert_array_equal(
        d[["deck", "stay_next", "programmed", "legacy_level"]],
        a[["deck", "stay_next", "programmed", "legacy_level"]],
    )
    np.testing.assert_array_equal(
        (d.scan % 2 == 1) == (d.index.get_level_values("task") == "affective"),
        a.points_first.astype(bool),
    )
    rows = []
    for group, ids in groups.items():
        block = events[events.subject.isin(ids)]
        for (task, k), v in block.groupby(["task", "programmed"]):
            size = v.groupby(["subject", "run"]).size()
            check(len(size) == 2 * len(ids), "Missing level")
            rows.append(
                dict(
                    group=group,
                    task=task,
                    level=k,
                    minimum=size.min(),
                    median=size.median(),
                    maximum=size.max(),
                    hits=len(v),
                    adjacent=v.stay_next.count(),
                    runs=len(size),
                )
            )
    store("counts", rows)
    old = []
    for t, g in events.groupby("task"):
        if t == "affective":
            g = g[g.run == 1]
            f, p = f_oneway(*(v.legacy_repeat for _, v in g.groupby("legacy_level")))
            df = 3
        else:
            r, p = pearsonr(g.legacy_level, g.legacy_repeat)
            f = r * r * (len(g) - 2) / (1 - r * r)
            df = 1
        old.append(
            dict(
                task=t,
                n=g.subject.nunique(),
                observations=len(g),
                F=f,
                p=p,
                df=df,
                df2=len(g) - 1 - df,
            )
        )
    store("old_behavior", old)


def acquisition():
    runs = tsv(W / "audit.tsv")
    events = []
    sources = {}
    for sub in groups["all21"]:
        folder = W / "cache" / sub
        sources.update(js(folder / "sources.json"))
        base = B if sub in groups["archive"] else E
        j = base / "jobs" / sub
        patch = (j / "logs/extraction.sha256").read_text().split()
        check(digest(Path(patch[1])) == patch[0], "Patch changed")
        raw = j / "pilot/input" / sub
        fmap = js(raw / "fmap" / f"{sub}_fieldmap.json")
        for t, i in KEYS:
            key = f"{t}_{i}"
            f = tsv(folder / f"{key}.tsv")
            f["subject"] = sub
            f["programmed"] = (
                f.points
                if t == "affective"
                else np.rint(10 * add_frequency(f).programmed)
            )
            adj = f.trial.shift(-1) - f.trial == 1
            np.testing.assert_array_equal(adj, f.stay_next.notna())
            np.testing.assert_array_equal(
                (f.deck.shift(-1) == f.deck)[adj], f.stay_next[adj]
            )
            events.append(f)
            stem = f"{sub}_task-{t}_run-{i:02}_bold"
            info = js(raw / "func" / (stem + ".json"))
            check(
                any(s.endswith(stem + ".nii.gz") for s in fmap["IntendedFor"])
                and info["B0FieldSource"] == fmap["B0FieldIdentifier"],
                "Fmap linkage",
            )
            which = (runs.subject == sub) & (runs.key == key)
            for col in (
                "SliceTiming",
                "PartialFourier",
                "SliceThickness",
                "SpacingBetweenSlices",
                "MagneticFieldStrength",
                "MultibandAccelerationFactor",
                "Manufacturer",
            ):
                runs.loc[which, col] = str(info.get(col, "absent"))
    check_events(pd.concat(events, ignore_index=True))
    rows = []
    groups2 = {
        "screen19": groups["screen19"],
        "other": set(groups["all21"]) - set(groups["screen19"]),
    }
    for name, ids in groups2.items():
        d = runs[runs.subject.isin(ids)]
        for k in d.drop(
            columns=[
                "key",
                "subject",
                "task",
                "scan",
                *ROIS,
                "V1V2",
                *[r + "_tsnr" for r in ROIS],
            ]
        ):
            for value, n in d[k].fillna("absent").value_counts().items():
                rows.append(dict(group=name, metric=k, value=value, runs=n))
        print(
            name, len(d), d.n.sum(), d.loc[d.scan == 1, "task"].value_counts().to_dict()
        )
    store("census", rows)
    cov = tsv(N / "coverage_recheck.tsv")
    rows = []
    for label, ids in groups.items():
        d = runs[runs.subject.isin(ids)]
        for rule in ["four", "six"]:
            x = cov[(cov.run == rule) & cov.subject.isin(ids)].copy()
            x["fraction"] = x.fitted / x.total
            wide = x.pivot(index="subject", columns="roi", values="fraction")
            passed = set(wide[wide.min(axis=1) >= 0.5].index)
            if rule == "four":
                np.testing.assert_allclose(wide, d.groupby("subject")[list(wide)].min())
            if rule == "six" and label == "direct20":
                check(
                    set(ids) - (set(wide.index) - passed) == set(groups["screen19"]),
                    "Extended rule",
                )
            for roi, y in wide.items():
                rows.append(
                    dict(
                        group=label,
                        rule=rule,
                        region=roi,
                        people=len(ids),
                        measured=len(y),
                        passes=len(passed),
                        min=y.min(),
                        mean=y.mean(),
                        median=y.median(),
                        max=y.max(),
                        below=(y < 0.5).sum(),
                        motion_fail=int((d.groupby("subject").fd50.max() > 65).sum()),
                    )
                )
    store("coverage", rows)
    return sources


def folds():
    target = tsv(W / "target.tsv")
    q = target[target.subject.isin(groups["screen19"])].copy()
    for k, name in [("P", "programmed"), ("U", "shift_pp")]:
        for col in ["net", "net_surprise"]:
            q[f"{k}_{col}_total"] = q[name] * q[f"{k}_{col}"]
    store("retained", summary(q, q.columns.drop(["subject", "run"])))
    f = tsv(W / "folds.tsv")
    f = f[f.subject.isin(groups["screen19"])]
    check(
        not f.duplicated(["subject", "roi", "source", "i", "j", "model"]).any(),
        "Duplicate folds",
    )
    ref = tsv(W / "transfer.tsv")
    d = ref[
        (ref.subject.isin(groups["screen19"]))
        & (ref.spec == "primary")
        & (ref.direction != "both")
    ].rename(columns={"direction": "source"})
    keys = ["subject", "model", "roi", "source"]
    a = f.groupby(keys)[["P", "U"]].mean()
    b = d.set_index(keys)[["P", "U"]].sort_index()
    check(
        a.index.equals(b.index) and (f.groupby(keys).size() == 4).all(),
        "Run pair mismatch",
    )
    np.testing.assert_allclose(a, b, atol=1e-12)
    keys = keys[1:] + ["i", "j"]
    store(
        "folds",
        [
            dict(zip(keys, labels, strict=True), metric=k, **interval(g[k]))
            for labels, g in f.groupby(keys)
            for k in ["P", "U"]
        ],
    )
    rows = []
    for direction, z in ref[
        ref.subject.isin(groups["screen19"]) & (ref.model == 24)
    ].groupby("direction"):
        for width in (2, 3):
            for multiplier in ("0.25", "1", "4"):
                for k in ("P", "U", "T"):

                    def get(spec):
                        a = z[z.spec == spec].pivot(
                            index="subject", columns="roi", values=k
                        )
                        return contrasts(a)["ventral-dorsal"]

                    base = get(
                        "primary" if multiplier == "1" else "ridge_" + multiplier
                    )
                    y = get(f"pooled{width}_{multiplier}")
                    rows.append(
                        dict(
                            direction=direction,
                            width=width,
                            multiplier=multiplier,
                            metric=k,
                            **interval(base - y),
                        )
                    )
    store("pooling", rows)


def provenance(sources):
    collections = {
        "stage": sources,
        "analysis_inputs": list((W / "cache").glob("*/*"))
        + [W / "groups.json", W / "audit.tsv"],
        "provenance": [
            H / "audit/recovery-v1/roster.tsv",
            N / "coverage_recheck.tsv",
            A / "bincheck.tsv",
            B / "manuscript/extension/magnitude_summary.tsv",
            E / "paired/transfer_participants.tsv",
            F / "pooling01/participants.tsv",
            F / "pooling01/summary.tsv",
            *list((B / "refs").glob("*")),
        ],
        "archive": [
            f
            for folder in ("maps1", "residuals", "sim1", "rsa2")
            for f in (A / folder).rglob("*")
            if f.is_file()
        ],
        "comparison": [
            f
            for folder in ("study19", "results")
            for f in (N / folder).rglob("*")
            if f.suffix in (".rds", ".tsv", ".json") and "guess" not in f.name
        ],
        "container": [H / "containers/fmriprep-26.0.0.sif"],
    }
    rows = []
    for name, files in collections.items():
        data = (
            files
            if isinstance(files, dict)
            else {str(f): digest(f) for f in sorted(files)}
        )
        m = W / (name + "_hashes.json")
        m.write_text(json.dumps(data, sort_keys=True))
        rows.append(
            dict(
                source=name,
                files=len(data),
                hash=digest(m) if len(data) > 1 else next(iter(data.values())),
            )
        )
    store("hashes", rows)


if __name__ == "__main__":
    folds()
    sources = acquisition()
    bins = tsv(A / "bincheck.tsv")
    store(
        "bins",
        bins.drop(columns=["subject", "run"])
        .groupby("source_table")
        .sum()
        .reset_index(),
    )
    checks = pd.concat(
        [tsv(A / "residuals" / s / "verified.tsv") for s in groups["archive"]]
    )
    store(
        "archive_qc",
        summary(checks, ["df", "t_error_p999", "sd_error_p999", "min_corr_z"]),
    )
    store("archive_trend", tsv(B / "manuscript/extension/magnitude_summary.tsv"))
    provenance(sources)
