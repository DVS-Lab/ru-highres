"""Clock spacing and behavioral support checks for alternating-task transfer."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import pydicom
from audit_missing import scan_clock
from source_audit import files
from main_context import original, read_scores, mean_person, stratify
from study import put, infer
from source_order import order_test
from manuscript_stats import tsv
from feedback import check
from transfer import targets_for, ICT
from searchlight import label_set


def pair_times(folder):
    paths = sorted(
        [
            p
            for p in folder.glob("*/*")
            if p.is_dir()
            and "bold" in p.name.lower()
            and "registration" not in p.name.lower()
        ],
        key=lambda p: int(p.name.split("_")[-1]),
    )
    start = []
    for p in paths[:4]:
        ds = pydicom.dcmread(
            files(p)[0],
            stop_before_pixels=True,
            specific_tags=[
                "InstanceNumber",
                "AcquisitionTime",
                "RepetitionTime",
                "SeriesNumber",
            ],
        )
        check(
            ds.InstanceNumber == 1
            and ds.RepetitionTime == 2000
            and ds.SeriesNumber == int(p.name.split("_")[-1]),
            "Acquisition clock",
        )
        start.append(scan_clock(ds))
    gaps = np.diff(start) - 326 * 2
    check(len(gaps) == 3 and min(gaps) > 0, "Clock ordering")
    return gaps


def support(s):
    f = Path(os.environ["W"]) / "cache" / s
    folder = Path(os.environ["T2"]) / (os.environ["RU_DICOM_PREFIX"] + s[4:])
    gaps = pair_times(folder)
    summaries = []
    for run in [1, 2]:
        d = tsv(f / f"{ICT}_{run}.tsv")
        (y, _), _ = targets_for(d, ICT)
        rec = dict(subject=s, run=run)
        for j, label in enumerate(["programmed", "shift_pp"]):
            energy = y[:, j] ** 2
            rec[label + "_max"] = energy.max()
            rec[label + "_effective"] = 1 / (energy @ energy)
            rec[label + "_early"] = energy[d.trial <= 10].sum()
            rec[label + "_fragile"] = 0
            for i in d.index:
                try:
                    label_set(d.drop(i).reset_index(drop=True), ICT, [label])
                except ValueError as e:
                    if str(e) != "Insufficient residual target variation":
                        raise
                    rec[label + "_fragile"] += 1
        summaries.append(rec)
    return gaps, summaries


def main():
    w, _, first = original()
    q = read_scores(w, first)
    o = Path(os.environ["O"])
    with ProcessPoolExecutor(5) as pool:
        gaps, records = zip(*pool.map(support, first.index))
    d = pd.DataFrame(sum(records, []))
    d.to_csv(o / "support.tsv", sep="\t", index=False)
    rows = []
    for metric in d.columns[2:]:
        for run, v in d.groupby("run"):
            b = v.set_index("subject").loc[first.index, metric]
            rows.append(
                dict(
                    metric=metric,
                    run=run,
                    mean=b.mean(),
                    median=b.median(),
                    min=b.min(),
                    max=b.max(),
                    nonzero=(b > 0).sum(),
                    ACT_first=b[first].mean(),
                    ICT_first=b[~first].mean(),
                )
            )
    put("main_target_support", rows)
    g = np.stack(gaps)
    edges = (
        q.pivot_table(index="subject", columns="pair", values="D")
        .loc[first.index, [12, 23, 34]]
        .values
    )
    shortest = np.argmin(g, 1)
    longest = np.argmax(g, 1)
    ix = np.arange(len(g))
    check((shortest != longest).all(), "Uninformative spacing")
    a = edges[ix, shortest]
    b = edges[ix, longest]
    rows = []
    for k, u in [
        ("seconds_short", g.min(1)),
        ("seconds_long", g.max(1)),
        ("seconds_mean", g.mean(1)),
        ("shortest", a),
        ("longest", b),
        ("short_minus_long", a - b),
    ]:
        rows.append(dict(metric=k, **infer(u), **order_test(u, first)))
    put("main_spacing", rows)
    ref = mean_person(q, first)
    tests = []
    interactions = []
    for label in ("12", "23", "34", "14"):
        reduced = mean_person(q[q.pair != int(label)], first)
        tests.extend(stratify(reduced, first, "without_" + label, ["D"]))
        interactions.append(dict(removed=label, **order_test(reduced.D, first)))
    for task in ("ACT", "ICT"):
        for run in [1, 2]:
            keep = np.where(q.source == task, q.i, q.j) != run
            reduced = mean_person(q[keep], first)
            name = f"{task}_{run}"
            tests.extend(stratify(reduced, first, "without_" + name, ["D"]))
            interactions.append(dict(removed=name, **order_test(reduced.D, first)))
    put("main_omissions", tests)
    put("main_omission_order", interactions)
    x = ref.D.values
    put(
        "main_covariation",
        [
            dict(
                metric=k, r=np.corrcoef(x, u)[0, 1], spearman=spearmanr(x, u).statistic
            )
            for k, u in [
                ("mean_gap", g.mean(1)),
                (
                    "peak_P_energy",
                    d.groupby("subject").programmed_max.max().loc[first.index].values,
                ),
                (
                    "peak_U_energy",
                    d.groupby("subject").shift_pp_max.max().loc[first.index].values,
                ),
            ]
        ],
    )
    print("Verified chronological spacing", len(first))


if __name__ == "__main__":
    main()
