"""Sensitivity tables, gated on separate registration and synchronization review."""

import os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from gap_stage import paths, cohort
from gap_compare import compare, summarize
from manuscript_stats import tsv
from feedback import check
from prepare import js
from study import put, infer, REGS


def checked():
    o, prev, _, rec, w = paths()
    s = cohort()[0]
    people = js(prev / "eligible.json") + [os.environ["SUB"], s]
    check(sorted(people) == sorted(js(w / "groups.json")["screen19"]), "Roster")
    clock = tsv(rec / "clock.tsv")
    check(
        clock.assigned.all()
        and len(clock) == 2 * len(people) - 1
        and clock.residual.abs().max() < 2,
        "Check pairing",
    )
    a = tsv(o / "support_check.tsv")
    a = a[a.subject == s]
    check(
        len(a) == 2 and (a.rate <= 0.2).all() and (a.V1V2 >= 20).all(),
        "Motion or visual support",
    )
    check(a[[k for k in REGS if k != "V1V2"]].min().min() >= 0.5, "Anatomical support")
    check(
        (
            a[["gain_mid", "loss_mid", "gain_start", "loss_start"]].min(axis=1) >= 5
        ).all(),
        "Incomplete windows",
    )
    d = tsv(o / "export/deletion.tsv")
    b = d.query("roi=='ventral' and method=='matched_nominal'").set_index("metric")
    check(
        b.loc["pattern_r", "median"] >= 0.8
        and abs(b.loc["transfer", "change"]) <= 0.05,
        "Review deletion effects",
    )
    check(os.environ.get("REVIEWED_GAPS") == "yes", "Manual QC required")
    return people


def score(args):
    s, first, restricted = args
    return compare(s, s == cohort()[0], first, restricted)


def group(d, people, estimator, source):
    rows = []
    for roi, f in d.groupby("roi"):
        for tag, ids in [
            ("paired", people[:-2]),
            ("complete", people[:-1]),
            ("sensitivity", people),
        ]:
            for method in ["film", "full_nominal", "full_stamp"]:
                if method == "film" and (tag == "sensitivity" or estimator == "reml"):
                    continue
                main = f[(f.method == method) & f.subject.isin(ids)]
                if tag == "sensitivity":
                    target = f[
                        (f.subject == ids[-1])
                        & (f.method == method.replace("full", "replay"))
                    ]
                    main = pd.concat([main, target])
                check(
                    sorted(main.subject) == sorted(ids),
                    "Incomplete or duplicate roster",
                )
                metrics = ["act", "ict", "transfer", "one_transfer"]
                if tag == "paired" and source == "available":
                    metrics.append("auc")
                for name in metrics:
                    check(main[name].notna().all(), "Missing metric")
                    rows.append(
                        dict(
                            roi=roi,
                            group=tag,
                            source=source,
                            estimator="film" if method == "film" else estimator,
                            clock=method.split("_")[-1],
                            metric=name,
                            **infer(main[name], 0.5 if name == "auc" else 0),
                        )
                    )
    return rows


def main():
    o, *_ = paths()
    ids = checked()
    rows = []
    with ProcessPoolExecutor(5) as pool:
        for name, first, restricted in [
            ("available", False, False),
            ("first", True, False),
            ("available", False, True),
            ("first", True, True),
        ]:
            if not first and not restricted:
                d = pd.concat(
                    [tsv(o / "control_scores.tsv"), tsv(o / "target_scores.tsv")]
                )
            else:
                d = pd.DataFrame(
                    sum(pool.map(score, [(s, first, restricted) for s in ids]), [])
                )
                d.to_csv(
                    o / f"scores_{name}_{int(restricted)}.tsv", sep="\t", index=False
                )
            if restricted and not first:
                summarize(d[d.subject != ids[-1]], "restricted_deletion")
                replay = pd.DataFrame(
                    sum([compare(s, True, False, True) for s in cohort()[1:]], [])
                )
                summarize(
                    replay[
                        replay.method.isin(
                            [
                                "full_nominal",
                                "matched_nominal",
                                "replay_nominal",
                                "replay_stamp",
                            ]
                        )
                    ],
                    "restricted_replay",
                )
            rows.extend(group(d, ids, "reml" if restricted else "adjacent", name))
    put("cohorts", rows)


if __name__ == "__main__":
    main()
