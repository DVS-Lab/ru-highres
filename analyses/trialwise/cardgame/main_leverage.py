"""Test dependence on sparse behavioral support; never filter by neural score."""

import os
from pathlib import Path
import numpy as np
from manuscript_stats import tsv
from feedback import check
from source_order import order_test
from study import put, infer
from main_context import original, assemble, read_scores, mean_person, stratify


def supported(q, support):
    key = np.where(q.source == "ICT", q.i, q.j)
    valid = support.set_index(
        ["subject", "run"], verify_integrity=True
    ).programmed_fragile
    selected = valid.loc[list(zip(q.subject, key))].to_numpy() == 0
    z = q[selected]
    check(
        z.subject.nunique() == q.subject.nunique()
        and z.groupby("subject").size().min() >= 4,
        "Missing participant",
    )
    return z


def main():
    w, _, first = original()
    o = Path(os.environ["O"])
    q = read_scores(w, first)
    ref = mean_person(q, first)
    clean = mean_person(supported(q, tsv(o / "support.tsv")), first)
    put("main_support_sensitivity", stratify(clean, first, "intact_support"))
    rows = []

    def record(label, v):
        rows.append(dict(comparison=label, **infer(v), **order_test(v, first)))

    record("intact_support", clean.D)
    record("intact_minus_base", clean.D - ref.D)
    scores = {}
    for tag in ["switch", "allruns"]:
        for k, d in tsv(o / f"{tag}_folds.tsv").groupby("method"):
            scores[k] = mean_person(assemble(d, first), first).D
    for m in ("5", "10"):
        for prefix in ["", "all"]:
            start = scores[prefix + "start_" + m]
            later = scores[prefix + "later_" + m]
            record(prefix + "start_minus_baseline_" + m, start - ref.D)
            record(prefix + "start_minus_later_" + m, start - later)
        record(
            "including_first_scan_" + m, scores["allstart_" + m] - scores["start_" + m]
        )
    put("main_change_by_order", rows)
    print("Full roster retained", len(clean))


if __name__ == "__main__":
    main()
