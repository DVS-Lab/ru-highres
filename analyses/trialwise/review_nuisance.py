"""Paired ROI nuisance sensitivity on the same BOLD runs using fixed OLS LS-A."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from feedback import check
from feedback_sensitivity import film_inputs, transfer
from manuscript_stats import holm, interval, tsv
from pilot import MOTION, run_data
from regional import LEVELS, contrasts


def motion24(frame):
    realign = frame[MOTION].to_numpy()
    deriv = np.diff(realign, axis=0, prepend=realign[:1])
    extra = pd.DataFrame(
        np.column_stack([deriv, realign**2, deriv**2]),
        columns=[k + suffix for suffix in ("_d1", "_sq", "_d1_sq") for k in MOTION],
        index=frame.index,
    )
    check(not frame.columns.intersection(extra.columns).size, "Already expanded")
    return pd.concat([frame, extra], axis=1)


def variants(frame):
    base = frame.to_numpy(float)
    yield "standard", base
    yield "motion24", motion24(frame).to_numpy(float)
    # Removing spikes alone does not reproduce historical preprocessing.
    yield (
        "without_spikes",
        frame.loc[:, ~frame.columns.str.startswith("motion_outlier")].to_numpy(float),
    )


def analyze(sub, batch):
    _, masks, events, levels = film_inputs(batch, sub)
    audit = batch / "first-level/reliability" / sub
    func = batch / "jobs" / sub / "derivatives" / sub / "func"
    with np.load(batch / "first-level/results" / sub / "grid.npz") as grid:
        union = np.zeros(tuple(grid["shape"]), bool)
        union[tuple(grid["indices"].T)] = True
        ref = nib.Nifti1Image(union.astype("uint8"), grid["affine"])
    arrays = {}
    dfs = {}
    for (task, i), rows in events.items():
        key = f"{task}_{i}"
        stem = f"{sub}_task-{task}_run-{i:02}"
        _, confounds, _, names, signal = run_data(func, stem, ref, union)
        frame = tsv(audit / f"{key}_lsa.tsv")
        np.testing.assert_allclose(frame[names], confounds, atol=1e-9)
        n = len(rows)
        check(
            frame.columns[:n].tolist() == [f"outcome_{k}" for k in rows.trial],
            "Trial order mismatch",
        )
        for name, design in variants(frame):
            inverse = np.linalg.pinv(design, rcond=1e-10)[:n]
            np.testing.assert_allclose(
                inverse @ design, np.eye(n, design.shape[1]), atol=1e-7
            )
            values = inverse @ signal
            if name == "standard":
                np.testing.assert_allclose(
                    values,
                    np.load(audit / f"{key}_lsa_betas.npy"),
                    atol=1e-6,
                    rtol=1e-6,
                )
            arrays.setdefault(name, {})[task, i] = values
            dfs.setdefault(name, []).append(len(design) - np.linalg.matrix_rank(design))
    records = []
    for name, data in arrays.items():
        scores, _ = transfer(data, masks, events, False)
        for row in scores:
            if row["train"] != "both":
                continue
            roi = row["roi"]

            def maps(task, idx, data=data, roi=roi):
                return np.stack(
                    [
                        data[task, idx][levels[task, idx] == k][:, masks[roi]].mean(0)
                        for k in LEVELS
                    ]
                )

            pair = [
                np.stack([maps(task, i) for i in [1, 2]])
                for task in ["affective", "informative"]
            ]
            rsa = contrasts(*pair)
            records.append(
                dict(
                    subject=sub,
                    roi=roi,
                    model=name,
                    min_df=min(dfs[name]),
                    separation=rsa["independent_average"],
                    task_difference=rsa["independent_difference"],
                    transfer=row["programmed_minus_shift"],
                )
            )
    print(sub, "checked", flush=True)
    return records


def run(batch, out, workers):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects) == 19, "Check cohort")
    out.mkdir(mode=0o700)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(partial(analyze, batch=batch), subjects)
        frame = pd.DataFrame([r for part in rows for r in part])
    frame.to_csv(out / "participants.tsv", index=False, sep="\t")
    summaries = []
    for metric in ("separation", "task_difference", "transfer"):
        for roi, d in frame.groupby("roi"):
            paired = d.pivot(index="subject", columns="model", values=metric)
            for name in paired:
                x = paired[name]
                summaries.append(
                    dict(metric=metric, roi=roi, model=name, **interval(x))
                )
                if name != "standard":
                    summaries.append(
                        dict(
                            metric=metric,
                            roi=roi,
                            model=name + "_minus_standard",
                            **interval(x - paired.standard),
                        )
                    )
    table = pd.DataFrame(summaries)
    table["holm_four"] = table.groupby(["metric", "model"]).p.transform(holm)
    table.to_csv(out / "nuisance_summary.tsv", sep="\t", index=False)
    print(frame.groupby("model").min_df.min())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
