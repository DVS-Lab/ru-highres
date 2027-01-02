"""Read only screened aggregate checkpoints from the existing data tables."""

import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd


def main():
    folder = Path(os.environ["TABLES"])
    dest = Path(os.environ["REVIEW"]) / "tables"

    def source(k):
        (f,) = folder.glob(f"{k}_*.csv")
        return pd.read_csv(f, encoding="utf-8-sig")

    def save(d, name):
        if d.empty:
            raise ValueError(name)
        d.to_csv(dest / (name + ".tsv"), sep="\t", index=False)

    def check(name):
        return pd.read_csv(dest / (name + ".tsv"), sep="\t")

    r = source(2)
    reg = ["VS", "DS", "AH", "PH", "V1/V2"]
    d = r[(r.Sample == "Screened") & r["Region or comparison"].isin(reg)]
    names = [
        "within points",
        "within programmed",
        "within experienced",
        "within surprise bits",
        "within unsigned update",
        "act",
        "ict",
        "mean difference",
        "centered task distance",
        "raw centered task",
        "diag centered task",
        "raw full task",
        "diag full task",
        "shrink full task",
        "independent D",
        "pooled D",
        "independent G",
        "pooled G",
    ]
    save(
        d[
            d.Model.isin(
                [
                    "24-term FILM",
                    "24 motion / matched",
                    "24 motion / count rank",
                    "24 motion / programmed",
                ]
            )
            & d["Measure and settings"].isin(names)
        ],
        "context_rsa",
    )
    x = source(3)
    sel = x[
        (x.Analysis == "Transfer")
        & (x.Sample == "Screened")
        & (x.Model == "24 motion / primary")
        & x["Measure and settings"].isin(["P", "U", "T", "P strict", "U strict"])
        & x["Region or comparison"].isin(
            reg + ["VS-DS", "VS-AH", "Striatum minus hippocampus"]
        )
    ]
    save(sel, "context_transfer")
    scale = pd.read_csv(os.environ["SCALE_TABLE"])
    np.testing.assert_allclose(
        scale.estimate, x.set_index("Key").loc[scale.table3_key, "Estimate"], atol=1e-8
    )
    save(scale, "scale")
    save(source(7).query("Key==700176"), "surprise_control")
    q = source(9)
    save(
        q[
            q["sample"].eq("main")
            & q.Analysis.isin(["striatum", "specificity", "regional", "repeat"])
        ],
        "context_regional",
    )
    for key, est, target in zip(
        [900097, 900107, 900131, 900141, 900185, 900189, 900223, 900244],
        ["ar", "ar", "film", "film", "ar", "film", "ar", "film"],
        ["VS_task", "DS_task"] * 2 + ["interaction"] * 4,
    ):
        obs = (
            check("regional")
            .query("method==@est and pair=='both' and term==@target")
            .iloc[0]
        )
        ref = q[q.Key == key].iloc[0]
        np.testing.assert_allclose(
            [obs[k] for k in ["mean", "low", "high", "t", "p"]],
            [2 * ref["mean"], 2 * ref.low, 2 * ref.high, ref.t, ref.p],
            atol=1e-9,
        )
    for key, roi in [(301384, "VS-DS"), (301385, "VS-AH")]:
        obs = (
            check("mask_transfer")
            .query("roi==@roi and term=='T' and mask=='original'")
            .iloc[0]
        )
        ref = x[x.Key == key].iloc[0]
        np.testing.assert_allclose(
            [obs[k] for k in ["mean", "low", "high", "p"]],
            ref[["Estimate", "Lower 95%", "Upper 95%", "Unadjusted p"]].astype(float),
            atol=1e-8,
        )
    save(
        source(10).query("sample=='main' and Analysis in ['h4','identity']"),
        "context_order",
    )
    save(source(12).query("study=='Present'"), "context_behavior")
    products = source(13)
    save(source(14), "context_position")
    d = source(16).query("Study=='Present' and Key<1600102")
    with ZipFile(os.environ["VERIFIED"]) as archive:
        frozen = pd.read_csv(
            archive.open("Checks/13_Feedback_products.csv"), encoding="utf-8-sig"
        )
        pd.testing.assert_frame_equal(products, frozen)
        sampling = pd.concat(
            [
                pd.read_csv(archive.open(f"Sampling/{name}.tsv"), sep="\t").query(
                    "study=='current'"
                )
                for name in ("preference", "prediction")
            ]
        )
        selected = d.set_index("Key").loc[[1600025, 1600026, 1600038, 1600027, 1600016]]
        np.testing.assert_allclose(
            selected["Estimate"],
            sampling.set_index("metric").loc[selected["Metric"], "mean"],
            atol=0.00005,
            rtol=0,
        )
        save(products, "context_products")
        save(d, "context_learning")
        history = []
        for j in ("ar", "film", "ar_sensitivity", "film_sensitivity"):
            v = pd.read_csv(archive.open("History/" + j + ".tsv"), sep="\t")
            history.append(v.query("run=='both' and roi=='gap'").assign(source=j))
        save(pd.concat(history), "frequency_controls")
        save(
            pd.read_csv(archive.open("Postscan/split_sensitivity.tsv"), sep="\t"),
            "split",
        )
    print("Focal regional, transfer, signal, rank and pooling checkpoints verified")


if __name__ == "__main__":
    main()
