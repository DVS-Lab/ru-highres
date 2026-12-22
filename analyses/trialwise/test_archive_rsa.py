"""Synthetic checks for the archived map and repeated-measures audit."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_ind, ttest_rel

from archive_bins import programmed
from archive_maps import REGIONS, sources
from archive_rsa import estimates, striatum, summarize, verify_checkpoint


def test_original_triangle_and_independent_blocks():
    rng = np.random.default_rng(2024)
    a, b = rng.normal(size=(2, 3, 4, 40))
    observed = estimates(a, b)
    upper = np.corrcoef(np.vstack((a[0], b[0])))[np.triu_indices(8, 1)]
    np.testing.assert_allclose(
        observed["level2"],
        [
            upper[[0, 1, 2, 7, 8, 13]].mean(),
            upper[22:].mean(),
            upper[[3, 4, 5, 6, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21]].mean(),
        ],
    )
    r = np.corrcoef(np.vstack([*a[1:], *b[1:]]))

    def off(x):
        return (x.sum() - np.trace(x)) / 12

    np.testing.assert_allclose(
        observed["separate"],
        [off(r[:4, 4:8]), off(r[8:12, 12:]), (r[:4, 12:].sum() + r[4:8, 8:12].sum()) / 32],
    )
    assert np.isclose(observed["all_pairs"][2], r[:8, 8:].mean())
    changed = estimates(a * np.array([-1, 1, 1])[:, None, None], b)
    for method in ["pooled", "separate", "all_pairs"]:
        np.testing.assert_array_equal(observed[method], changed[method])
    with pytest.raises(ValueError):
        estimates(a[:2], b)


def test_sources(tmp_path):
    folder = tmp_path / "example"
    level2 = folder / "L2_task-inf_model-03_subj.gfeat"
    level2.mkdir(parents=True)
    fsf = level2 / "design.fsf"
    design = "set fmri(multiple) 2\n" + "".join(
        f'set feat_files({i}) "example/L1_task-inf_model-03_run-{i:02}_subj.feat"\n' for i in (1, 2)
    )
    fsf.write_text(design)
    maps = list(sources(folder, "letters_subj"))
    assert len(maps) == 12 and maps[3] == (0, 4, level2 / "cope4.feat", 1)
    assert maps[-1] == (2, 4, folder / "L1_task-inf_model-03_run-02_subj.feat", 4)
    fsf.write_text(design.replace("run-02", "run-01"))
    with pytest.raises(ValueError, match="source mismatch"):
        list(sources(folder, "letters_subj"))


def test_checkpoint_values_and_label_order(tmp_path):
    rng = np.random.default_rng(33)
    rows = []
    saved = [{}, {}]
    lines = []
    labels = list(range(501, 520))
    for i, roi in enumerate(REGIONS, 1):
        a, b, c = rng.normal(size=(3, len(labels)))
        saved[0][i] = a.tolist()
        saved[1][i] = (b - c).tolist()
        lines.append(f"Ttest_indResult(statistic={ttest_ind(a - c, b - c).statistic}, pvalue=0)")
        for sub, x, y, z in zip(labels, a, b, c, strict=True):
            rows.append(
                dict(
                    subject=f"sub-{sub}",
                    roi=roi,
                    method="level2",
                    mask="notebook",
                    model="letters_other",
                    within_act=x,
                    act=x - z,
                    ict=y - z,
                    difference=x - y,
                    average=(x + y) / 2 - z,
                )
            )
    cells = [{} for _ in range(14)]
    cells[2]["source"] = [f"subjects = {labels}"]
    cells[13]["outputs"] = [{"text": ["\n".join(lines + ["unused", *map(str, saved)])]}]
    path = tmp_path / "notebook.ipynb"
    path.write_text(json.dumps({"cells": cells}))
    frame = pd.DataFrame(rows[::-1])
    verify_checkpoint(path, frame)
    table = pd.DataFrame(striatum(frame)).set_index("term")
    d = frame.pivot(index="subject", columns="roi", values="difference")
    assert np.isclose(table.loc["interaction", "F"], ttest_rel(d.dorsal, d.ventral).statistic ** 2)
    frame.loc[0, "ict"] += 0.1
    with pytest.raises(AssertionError):
        verify_checkpoint(path, frame)


def test_paired_contrasts():
    rng = np.random.default_rng(74)
    rows = []
    for subject in range(7):
        for method in ("pooled", "separate"):
            a, b, c = rng.normal(size=3)
            rows.append(
                dict(
                    subject=subject,
                    model="x",
                    roi="y",
                    mask="z",
                    method=method,
                    within_act=a,
                    within_ict=b,
                    across=c,
                    act=a - c,
                    ict=b - c,
                    difference=a - b,
                    average=(a + b) / 2 - c,
                )
            )
    df = pd.DataFrame(rows).sample(frac=1, random_state=3)
    result = pd.DataFrame(summarize(df))
    change = result.query("metric=='difference' and method=='pooling_change'").iloc[0]
    t = df.pivot(index="subject", columns="method", values="difference")
    assert change.n == 7 and np.isclose(change.t, ttest_rel(t.pooled, t.separate).statistic)
    assert programmed(3, "K") == 1 and programmed(1, "D") == 4 and programmed(2, "D") == 3
