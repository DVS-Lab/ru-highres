"""Compare archived level-two RSA with pooled and separated level-one Z maps."""

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from archive_maps import REGIONS
from archived_design import MODELS
from feedback import check
from regional import OFF, similarities

GROUP = ["model", "mask", "roi"]


def within(a, b):
    return similarities(a, a)[OFF].mean(), similarities(b, b)[OFF].mean(), similarities(a, b).mean()


def estimates(a, b):
    """Map order: FEAT level two, first run and second run, each with four levels."""
    check(a.shape == b.shape and a.shape[:2] == (3, 4) and a.ndim == 3, "Expected 3 x 4 maps")
    # Average correlations, not spatial patterns, in the held-out analysis.
    cross = np.array([[similarities(x, y).mean() for y in b[1:]] for x in a[1:]])
    separate = [similarities(x[1], x[2])[OFF].mean() for x in (a, b)]
    return {
        "level2": within(a[0], b[0]),
        "pooled": within(a[1:].mean(axis=0), b[1:].mean(axis=0)),
        "separate": (*separate, (cross[0, 1] + cross[1, 0]) / 2),
        "all_pairs": (*separate, cross.mean()),
    }


def participant(subject, data):
    for roi in REGIONS:
        for model in ("letters_subj", "letters_other"):
            full = data[roi]
            common = full & data["points_support"] & data[model + "_support"]
            for mask, keep in (("notebook", full), ("common", common)):
                n = int(keep.sum())
                if n < 3:
                    raise ValueError(f"Insufficient voxels: {subject} {model} {roi} {mask}")
                values = estimates(data["points"][:, :, keep], data[model][:, :, keep])
                for method, (a, b, c) in values.items():
                    check(
                        np.isfinite([a, b, c]).all(),
                        f"Undefined correlation: {subject} {roi} {method}",
                    )
                    yield dict(
                        subject=subject,
                        model=model,
                        roi=roi,
                        mask=mask,
                        nvox=n,
                        method=method,
                        within_act=a,
                        within_ict=b,
                        across=c,
                        act=a - c,
                        ict=b - c,
                        difference=a - b,
                        average=(a + b) / 2 - c,
                    )


def paired(x):
    sem = stats.sem(x)
    mean = np.mean(x)
    radius = stats.t.ppf(0.975, len(x) - 1) * sem
    test = stats.ttest_1samp(x, 0)
    return dict(
        n=len(x), mean=mean, lo=mean - radius, hi=mean + radius, t=test.statistic, p=test.pvalue
    )


def summarize(frame):
    for keys, block in frame.groupby(GROUP):
        labels = dict(zip(GROUP, keys, strict=True))
        table = block.set_index(["subject", "method"]).sort_index()
        for method, part in block.groupby("method"):
            for metric in (
                "within_act",
                "within_ict",
                "across",
                "act",
                "ict",
                "difference",
                "average",
            ):
                result = paired(part[metric])
                if metric == "difference":
                    # Historical diagnostic only. Both conditions are repeated measures.
                    for name, a, b in (
                        ("adjusted", part.act, part.ict),
                        ("raw", part.within_act, part.within_ict),
                    ):
                        legacy = stats.ttest_ind(a, b)
                        result["unpaired_" + name + "_t"] = legacy.statistic
                        result["unpaired_" + name + "_p"] = legacy.pvalue
                yield dict(**labels, method=method, metric=metric, **result)
        for metric in ("act", "ict", "difference", "average"):
            wide = table[metric].unstack()
            yield dict(
                **labels,
                method="pooling_change",
                metric=metric,
                **paired(wide.pooled - wide.separate),
            )


def verify_checkpoint(path, frame):
    """Compare saved values without executing any notebook cells."""
    notebook = json.loads(path.read_text())
    cells = notebook["cells"]
    labels = ast.literal_eval("".join(cells[2]["source"]).split("=", 1)[1].strip())
    check(len(labels) == len(set(labels)) == 19, "Unexpected notebook cohort")
    output = "".join(cells[13]["outputs"][0]["text"]).splitlines()
    check(len(output) == 7, "Unexpected checkpoint output")
    # The checkpoint prints ACT means and ICT-minus-across, not all three bars.
    expected = [ast.literal_eval(x) for x in output[5:]]
    level2 = frame.query('method=="level2" and mask=="notebook" and model=="letters_other"')
    for k, roi in enumerate(REGIONS, 1):
        part = level2[level2.roi == roi].set_index("subject").loc[[f"sub-{s}" for s in labels]]
        for metric, ref in zip(("within_act", "ict"), expected, strict=True):
            np.testing.assert_allclose(part[metric], ref[k], atol=1e-10, rtol=0)
        t = float(output[k - 1].split("statistic=")[1].split(",")[0])
        np.testing.assert_allclose(
            stats.ttest_ind(part.act, part.ict).statistic, t, atol=1e-10, rtol=0
        )


def striatum(frame):
    # Each two-level repeated-measures F equals the corresponding paired t squared.
    for keys, part in frame.groupby(["model", "mask", "method"]):
        d = part.pivot(index="subject", columns="roi", values="difference")
        a = part.pivot(index="subject", columns="roi", values="average")
        for name, contrast in [
            ("roi", a.dorsal - a.ventral),
            ("task", (d.dorsal + d.ventral) / 2),
            ("interaction", d.dorsal - d.ventral),
        ]:
            result = paired(contrast)
            yield dict(
                model=keys[0], mask=keys[1], method=keys[2], term=name, **result, F=result["t"] ** 2
            )


def analyze(maps, out, checkpoint=None):
    manifest = pd.read_csv(maps / "maps.tsv", sep="\t")
    expected = pd.MultiIndex.from_product(
        [manifest.subject.unique(), MODELS, range(3), range(1, 5)]
    )
    observed = pd.MultiIndex.from_frame(manifest[["subject", "model", "run", "level"]])
    check(
        len(manifest) == 19 * 36
        and observed.is_unique
        and expected.difference(observed).empty
        and len(expected) == len(manifest),
        "Incomplete map manifest",
    )
    rows = []
    for subject in sorted(manifest.subject.unique()):
        with np.load(maps / f"{subject}.npz") as data:
            rows.extend(participant(subject, data))
    frame = pd.DataFrame(rows)
    if checkpoint is not None:
        verify_checkpoint(checkpoint, frame)
    summary = pd.DataFrame(summarize(frame))
    out.mkdir(mode=0o700)
    pd.DataFrame(striatum(frame)).to_csv(out / "striatum.tsv", index=False, sep="\t")
    frame.to_csv(out / "participants.tsv", index=False, sep="\t")
    summary.to_csv(out / "summary.tsv", index=False, sep="\t", na_rep="n/a")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    analyze(**vars(parser.parse_args()))
