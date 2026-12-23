"""Re-extract anterior hippocampus from whole-slab FILM fits for coverage sensitivity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from feat_queue import save_table
from feedback import check
from feedback_sensitivity import film_inputs, transfer
from film_motion import checked
from film_motion_transfer import SCORES
from manuscript_stats import REGIONS, holm, interval, tsv
from pilot import voxels
from review_rsa import support
from visual_control import trial_rows

ROI = "anterior"
KEY = ["subject", "model", "train"]


def extract(sub, batch, expanded):
    ref, masks, coverage = support(batch, sub, batch / "jobs" / sub)
    mask = masks[ROI]
    _, _, events, _ = film_inputs(batch, sub)
    result = []
    for name, root, terms in [
        ("standard", batch / "feat-lsa", 6),
        ("motion24", expanded, 24),
    ]:
        arrays = {}
        for (task, run), rows in events.items():
            folder = root / sub / f"{task}_{run}.feat"
            meta = checked(folder, (sub, task, run))
            check(
                meta.get("realignment_terms", 6) == terms
                and meta["scan"] == rows.scan.iloc[0],
                "Unexpected fit",
            )
            pe = trial_rows(folder / "trials.tsv", rows).pe
            mean = voxels(folder / "mean_func.nii.gz", ref)[mask]
            check(
                mask.any()
                and (mean > 0).all()
                and (voxels(folder / "mask.nii.gz", ref)[mask] > 0).all()
                and (
                    voxels(folder / "stats/sigmasquareds.nii.gz", ref)[mask] > 0
                ).all(),
                "Missing fit inside participant mask",
            )
            values = np.stack(
                [voxels(folder / "stats" / f"pe{i}.nii.gz", ref)[mask] for i in pe]
            )
            arrays[task, run] = 100 * values.astype(float) / mean
            check(np.isfinite(arrays[task, run]).all(), "Invalid beta")
        scores, _ = transfer(arrays, {ROI: np.ones(mask.sum(), bool)}, events, False)
        result.append(
            pd.DataFrame(scores).assign(
                subject=sub, model=name, coverage=coverage[ROI], voxels=mask.sum()
            )
        )
    return pd.concat(result)[KEY + ["coverage", "voxels", *SCORES]]


def compare(data, original, rsa):
    full = data.set_index(KEY, verify_integrity=True).sort_index()
    old = (
        original.query("roi == @ROI and model in ['standard','motion24']")
        .set_index(KEY)
        .sort_index()
    )
    overlap = full[full.coverage >= 0.8]
    check(overlap.index.equals(old.index), "Changed released mask sample")
    np.testing.assert_allclose(overlap[SCORES], old[SCORES], atol=1e-6, rtol=0)
    reference = rsa.query("roi == @ROI and model == 'programmed'").set_index(
        "subject", verify_integrity=True
    )
    rows = []
    for model, frame in data.query("train == 'both'").groupby("model"):
        frame = frame.set_index("subject", verify_integrity=True).sort_index()
        check(
            frame.index.equals(reference.sort_index().index),
            "Different RSA and decoder participants",
        )
        np.testing.assert_allclose(
            frame[["coverage", "voxels"]],
            reference.loc[frame.index, ["coverage", "voxels"]],
        )
        for cutoff in (0.8, 0.5, 0.0):
            sample = frame[frame.coverage >= cutoff]
            for metric in SCORES:
                rows.append(
                    dict(
                        model=model,
                        cutoff=cutoff,
                        metric=metric,
                        **interval(sample[metric]),
                    )
                )
            if model == "standard":
                rows.append(
                    dict(
                        model="rsa",
                        cutoff=cutoff,
                        metric="independent_difference",
                        **interval(
                            reference.loc[sample.index, "independent_difference"]
                        ),
                    )
                )
    return pd.DataFrame(rows)


def regional_differences(data, original):
    """Test regional contrasts on paired participants, not differences of p-values."""
    rows = []
    for model, frame in data.query("train == 'both'").groupby("model"):
        other = original.query("model == @model and train == 'both' and roi != @ROI")
        scores = other.pivot(
            index="subject", columns="roi", values="programmed_minus_shift"
        )
        frame = frame.set_index("subject", verify_integrity=True)
        check(
            scores.index.equals(frame.sort_index().index)
            and not scores.isna().any().any(),
            "Incomplete regional pairs",
        )
        scores[ROI] = frame.programmed_minus_shift
        for cutoff in (0.8, 0.5, 0.0):
            family = []
            for a, b in combinations(reversed(REGIONS), 2):
                delta = scores[a] - scores[b]
                if ROI in (a, b):
                    delta = delta.loc[frame.index[frame.coverage >= cutoff]]
                family.append(
                    dict(
                        model=model,
                        cutoff=cutoff,
                        contrast=f"{a}_minus_{b}",
                        **interval(delta),
                    )
                )
            for entry, adjusted in zip(
                family, holm([r["p"] for r in family]), strict=True
            ):
                rows.append(dict(**entry, holm_any_pair=adjusted))
    return pd.DataFrame(rows)


def run(batch, expanded, original, rsa, out, workers):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(subjects) == len(set(subjects)), "Duplicate participant")
    out.mkdir(mode=0o700, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        data = pd.concat(
            pool.map(partial(extract, batch=batch, expanded=expanded), subjects)
        )
    baseline = tsv(original)
    summary = compare(data, baseline, tsv(rsa))
    save_table(out / "regions.tsv", regional_differences(data, baseline))
    save_table(out / "participants.tsv", data)
    save_table(out / "summary.tsv", summary)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("batch", "expanded", "original", "rsa", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
