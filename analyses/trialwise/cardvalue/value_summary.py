"""Participant-paired tests. Preserve failed run cells instead of averaging around them."""

import numpy as np
import pandas as pd
from manuscript_stats import tsv
from study import put
from value_data import OUT, estimate, adjust_family
from value_ridge import CLASSES


def pair(v, labels):
    if set(v.index.get_level_values(-1)) != set(labels):
        raise ValueError("Unexpected run labels")
    return v.unstack().reindex(columns=labels).mean(axis=1, skipna=False)


def differences(t):
    a = t["GN", "points"]
    out = {"lead": a}
    for k in ["GN", "GL", "NL", "salience"]:
        if (k, "U") in t:
            out[k + "_D"] = t[k, "points"] - t[k, "U"]
    for k in ["GL", "NL", "salience"]:
        if (k, "points") in t:
            out["points_GN-" + k] = a - t[k, "points"]
        if k + "_D" in out:
            out["D_GN-" + k] = out["GN_D"] - out[k + "_D"]
    for k in ("U", "S"):
        if ("salience", k) in t:
            out["salience_" + k] = t["salience", k]
    return out


def source(v):
    out = []
    cols = ["auc", "separation", "gain_auc", "loss_auc"]
    for (roi, model, kind), z in v.groupby(["roi", "model", "kind"]):
        for col in cols:
            if z[col].isna().all():
                continue
            mat = z.pivot(index="subject", columns="train", values=col)
            for run, x in [
                (0, mat.mean(axis=1, skipna=False)),
                (1, mat[1]),
                (2, mat[2]),
            ]:
                out.append(
                    dict(
                        roi=roi,
                        model=model,
                        kind=kind,
                        metric=col,
                        train=run,
                        **estimate(x, 0 if col == "separation" else 0.5),
                    )
                )
    vs = v[v.roi == "ventral"]
    for model, z in vs.groupby("model"):
        m = z.pivot(index=["subject", "train"], columns="kind", values="auc")
        for a, b in [
            ("pattern", "nuisance"),
            ("blocks", "nuisance_blocks"),
            ("pattern", "mean"),
            ("pattern", "blocks"),
        ]:
            if b not in m:
                continue
            out.append(
                dict(
                    roi="ventral",
                    model=model,
                    kind=a + "-" + b,
                    metric="auc",
                    train=0,
                    **estimate(pair(m[a] - m[b], [1, 2])),
                )
            )
    d = pd.DataFrame(out)
    main = (
        (d.roi == "ventral")
        & (d.kind == "pattern")
        & (d.train == 0)
        & (d.metric == "auc")
        & (d.model != "legacy")
    )
    adjust_family(d, main, "AUC4")
    put("source_tests", d)
    rot = np.load(OUT / "offsets.npy").reshape(17, 4, 2, -1).mean((0, 2))
    rows = []
    for k, r in zip(["GN", "NL", "GL", "salience"], rot, strict=True):
        observed = d.loc[main & (d.model == k), "mean"].item()
        rows.append(
            dict(
                model=k,
                observed=observed,
                draws=len(r),
                mean=r.mean(),
                low=np.quantile(r, 0.025),
                high=np.quantile(r, 0.975),
                tail=(1 + sum(abs(r - 0.5) >= abs(observed - 0.5))) / (len(r) + 1),
            )
        )
    put("schedule_rotations", rows)
    put(
        "class_counts",
        v[(v.roi == "ventral") & (v.kind == "pattern")]
        .groupby(["model", "train"])[["n1", "n2", "n3", "ntrain", "ntest"]]
        .agg(["min", "max", "sum"])
        .pipe(lambda a: a.set_axis(["_".join(k) for k in a.columns], axis=1))
        .reset_index(),
    )


def transfer(d):
    out = []
    paired = []
    for (roi, kind, src), frame in d.groupby(["roi", "kind", "source"]):
        for method in ("adjusted", "raw", "lowfd", "matched", "net_count"):
            use = frame.dropna(subset=[method])
            if use.empty:
                continue
            for j in (0, 1, 2):
                if j and method != "adjusted":
                    continue
                key = dict(roi=roi, kind=kind, source=src, method=method, run=j)
                v = frame.pivot(
                    index=["subject", "run"], columns=["model", "target"], values=method
                )
                t = v.xs(j, level=1) if j else (v.xs(1, level=1) + v.xs(2, level=1)) / 2
                t = t.dropna(axis=1, how="all")
                for (k, name), x in t.items():
                    out.append(dict(**key, model=k, target=name, **estimate(x)))
                    if name not in ("points", "extreme") and (k, "points") in t:
                        out.append(
                            dict(
                                **key,
                                model=k,
                                target="points-" + name,
                                **estimate(t[k, "points"] - x),
                            )
                        )
                if ("GN", "points") in t:
                    for name, x in differences(t).items():
                        paired.append(dict(**key, contrast=name, **estimate(x)))
    z = d[(d.source == "both") & (d.kind == "pattern")]
    for (k, name), a in z.groupby(["model", "target"]):
        m = a.pivot(index=["subject", "run"], columns="roi", values="adjusted")
        for roi in ("V1V2", "dorsal"):
            if roi in m:
                out.append(
                    dict(
                        roi="VS-" + roi,
                        kind="pattern",
                        source="both",
                        method="adjusted",
                        run=0,
                        model=k,
                        target=name,
                        **estimate(pair(m.ventral - m[roi], [1, 2])),
                    )
                )
    q = pd.DataFrame(paired)
    primary = (
        (q.roi == "ventral")
        & (q.kind == "pattern")
        & (q.source == "both")
        & (q.method == "adjusted")
        & (q.run == 0)
    )
    lead = q[primary & (q.contrast == "lead")].iloc[0]
    q.loc[primary & (q.contrast == "lead"), "family"] = "lead"
    q.loc[primary & (q.contrast == "GN_D"), "family"] = (
        "second" if lead["mean"] > 0 and lead.exact < 0.05 else "exploratory"
    )
    adjust_family(
        q,
        primary & q.contrast.isin(["D_GN-NL", "points_GN-GL", "points_GN-NL"]),
        "sources3",
    )
    adjust_family(
        q, primary & q.contrast.isin(["salience_U", "salience_S"]), "salience2"
    )
    put("transfer_matrix", out)
    put("paired_tests", q)
    put("primary", q[primary])
    missing = []
    for (k, src), a in d.groupby(["model", "source"]):
        missing.append(
            dict(model=k, source=src, rows=len(a), undefined=a.adjusted.isna().sum())
        )
    put("failed_scores", missing)


def main():
    for k in [
        "legacy",
        "value_score",
        "design_support",
        "value_recovery",
        "value_profile",
    ]:
        if (OUT / (k + ".exit")).read_text().strip() != "0":
            raise ValueError("Incomplete stage: " + k)

    def combine(label):
        return pd.concat(
            [tsv(OUT / (prefix + label + ".tsv")) for prefix in ["", "old_"]],
            ignore_index=True,
        )

    source(combine("source"))
    d = combine("scores")
    if not set(CLASSES).issubset(d.model):
        raise ValueError("Missing contrast")
    transfer(d)
    put(
        "map_repeat",
        [
            dict(roi=roi, model=model, metric=metric, **estimate(v.r))
            for (roi, model, metric), v in combine("stability").groupby(
                ["roi", "model", "metric"]
            )
        ],
    )
    print("Group tests completed")


if __name__ == "__main__":
    main()
