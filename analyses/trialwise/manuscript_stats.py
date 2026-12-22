"""Participant-level summaries for the manuscript figures; no trial-level inference."""

import json

import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp

from feedback import check

REGIONS = ("anterior", "posterior", "dorsal", "ventral")
KEY = ["subject", "roi"]


def tsv(path):
    return pd.read_csv(path, sep="\t")


def interval(values, reference=0.0):
    x = np.asarray(values, dtype=float)
    n = len(x)
    check(x.ndim == 1 and n > 1 and np.isfinite(x).all(), "Incomplete estimate")
    mean = x.mean()
    half = t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    stat, p = ttest_1samp(x, reference)
    return dict(
        n=n,
        mean=mean,
        low=mean - half,
        high=mean + half,
        reference=reference,
        t=stat,
        p=p,
        above=int((x > reference).sum()),
    )


def combine(frame, eligible):
    keys = KEY + ["train_task", "information"]
    check(not frame.duplicated(keys).any(), "Repeated transfer score")
    tasks = {"affective": "informative", "informative": "affective"}
    check((frame.train_task.map(tasks) == frame.test_task).all(), "Wrong test task")
    check(frame.r.between(-1, 1).all() and frame.auc.between(0, 1).all(), "Invalid scores")
    # Reject missing directions/targets before averaging. Pivot aligns both by person.
    expected = pd.MultiIndex.from_frame(eligible[KEY]).sort_values()
    pairs = frame.pivot(index=KEY, columns=["train_task", "information"], values=["r", "auc"])
    columns = pd.MultiIndex.from_product([["r", "auc"], list(tasks), ["programmed", "shift_pp"]])
    check(
        pairs.sort_index().index.equals(expected)
        and pairs.notna().all().all()
        and pairs.columns.sort_values().equals(columns.sort_values()),
        "Unpaired transfer scores",
    )
    result = {}
    for metric in ["r", "auc"]:
        for direction in [*tasks, "both"]:
            table = (
                (pairs[metric]["affective"] + pairs[metric]["informative"]) / 2
                if direction == "both"
                else pairs[metric][direction].copy()
            )
            table["difference"] = table.programmed - table.shift_pp
            result[metric, direction] = table
    return result


def contrast_rows(data, family, model, metrics, sample="available", direction="both"):
    rows = []
    for metric in metrics:
        values = data[metric].unstack("roi")
        base = 0.5 if family == "auc" and metric != "difference" else 0.0
        comparisons = {r: values[r].dropna() for r in REGIONS}
        if base == 0:
            comparisons["ventral_minus_dorsal"] = (values.ventral - values.dorsal).dropna()
        for region, series in comparisons.items():
            rows.append(
                dict(
                    family=family,
                    model=model,
                    sample=sample,
                    direction=direction,
                    metric=metric,
                    roi=region,
                    **interval(series, base),
                )
            )
    return rows


def holm(p):
    """Step-down adjusted p-values within one declared family, in original order."""
    order = np.argsort(p)
    values = np.array(p)[order] * np.arange(len(order), 0, -1)
    return np.minimum(1, np.maximum.accumulate(values))[np.argsort(order)]


def summarize(inputs, archive, diagnostics):
    matched = tsv(inputs / "matched_rsa.tsv")
    qc = tsv(inputs / "motion.tsv").set_index("subject", verify_integrity=True)
    programmed = matched.query("model=='programmed'")
    eligible = programmed.set_index(KEY, verify_integrity=True).sort_index()
    check(
        set(qc.index) == set(programmed.subject)
        and len(qc) == 19
        and qc.lower_motion.equals(qc.max_frames_over_half_mm / 326 <= 0.20)
        and qc.all_regions.equals(programmed.groupby("subject").size().reindex(qc.index) == 4)
        and set(eligible.index.get_level_values("roi")) == set(REGIONS),
        "Check cohort",
    )
    check(qc.first_task.isin(["affective", "informative"]).all(), "Missing task order")
    archive_data = tsv(archive).query("model=='letters_other' & mask=='notebook'")
    pairs = pd.MultiIndex.from_product([qc.index, REGIONS], names=KEY).sort_values()
    output = []
    original = {}
    for model in ["level2", "pooled", "separate"]:
        table = archive_data[archive_data.method == model].set_index(KEY).sort_index()
        check(table.index.equals(pairs), "Incomplete archived data")
        np.testing.assert_allclose(
            table.within_act - table.within_ict, table.difference, atol=1e-10
        )
        original[model] = table
        output.extend(
            contrast_rows(
                table,
                "archive",
                model,
                ["within_act", "within_ict", "across", "act", "ict", "difference"],
            )
        )
    change = original["pooled"][["difference"]] - original["separate"][["difference"]]
    output.extend(contrast_rows(change, "archive", "pooling_change", ["difference"]))
    for model in ["archive", "programmed", "count_rank"]:
        table = matched[matched.model == model].set_index(KEY).sort_index()
        check(table.index.equals(pairs if model == "archive" else eligible.index), "ROI mismatch")
        if model == "archive":
            np.testing.assert_allclose(
                table.independent_difference, original["separate"].difference, atol=1e-10
            )
        for family, prefix in [("separation", "independent_"), ("magnitude", "diagonal_trend_")]:
            group = table.filter(regex="^" + prefix).rename(
                columns=lambda k: k.removeprefix(prefix)
            )
            np.testing.assert_allclose(
                group.affective - group.informative, group.difference, atol=1e-10
            )
            for sample, include in [
                ("available", qc.index),
                ("lower_motion", qc.index[qc.lower_motion]),
            ]:
                selection = group[group.index.get_level_values("subject").isin(include)]
                output.extend(
                    contrast_rows(
                        selection, family, model, ["affective", "informative", "difference"], sample
                    )
                )

    scores = combine(tsv(inputs / "roi_subjects.tsv"), programmed)
    for (metric, direction), table in scores.items():
        for sample, include in [
            ("available", qc.index),
            ("lower_motion", qc.index[qc.lower_motion]),
        ]:
            selection = table[table.index.get_level_values("subject").isin(include)]
            output.extend(
                contrast_rows(
                    selection,
                    metric,
                    "standard",
                    ["programmed", "shift_pp", "difference"],
                    sample,
                    direction,
                )
            )

    result = pd.DataFrame(output)
    # Four anatomical tests per metric/model/sample, not across all exploratory decisions.
    result["holm_four"] = np.nan
    primary = result.roi.isin(REGIONS)
    groups = ["family", "model", "sample", "direction", "metric"]
    result.loc[primary, "holm_four"] = result[primary].groupby(groups).p.transform(holm)
    diagnostics = tsv(diagnostics).query("method=='FILM' and sample=='available'")
    for label in ["standard", "conditional", "no_time_exposure"]:
        row = diagnostics.query("model==@label & metric=='transfer_r'")
        check(len(row) == 1 and row.n.item() == len(qc), "Missing FILM sensitivity")
        if label == "standard":
            compare = scores["r", "both"].xs("ventral", level="roi")
            np.testing.assert_allclose(
                row[["programmed", "shift_pp", "difference"]].iloc[0],
                compare.mean(),
                rtol=0,
                atol=1e-7,
            )
    behavior = json.loads((inputs / "task-contrast-paired.json").read_text())
    for cohort, size in [("imaging", len(qc)), ("behavior", 21)]:
        for key in ["identity_gain", "slope"]:
            values = behavior[cohort][key]
            names = ("affective", "informative", "letters_minus_points")
            check(all(values[name]["n"] == size for name in names), "Check behavioral sample")
            np.testing.assert_allclose(
                values["informative"]["mean"] - values["affective"]["mean"],
                values["letters_minus_points"]["mean"],
                atol=1e-10,
            )
    return result, scores["r", "both"].xs("ventral", level="roi"), diagnostics, qc, behavior
