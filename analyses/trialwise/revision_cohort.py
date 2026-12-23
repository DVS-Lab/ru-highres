"""One anatomical eligibility decision per participant, shared across analyses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from subprocess import run
import time

import numpy as np
import pandas as pd

from feat_queue import save_table
from feedback import check
from guess_film import score
from guess_queue import validate
from guessing_transfer import MEASURES
from manuscript_stats import interval, tsv
from review_rsa import participant
from review_summary import compare as summarize_rsa
from reward_review import REGIONS, main_task, trends


def roster(rsa):
    data = rsa[rsa.roi.isin(REGIONS)]
    coverage = data.pivot(index="subject", columns="roi", values="coverage").reindex(
        columns=REGIONS
    )
    check(
        set(data.subject) == set(rsa.subject)
        and coverage.notna().all().all()
        and ((coverage >= 0) & (coverage <= 1)).all().all(),
        "Missing or invalid anatomical coverage",
    )
    return set(coverage.index[coverage.min(axis=1) >= 0.5])


def select(frame, subjects, key="subject"):
    result = frame.loc[frame[key].isin(subjects)].copy()
    check(set(result[key]) == subjects, "Incomplete common sample")
    return result


def models(review, out, subjects):
    for name, path in [
        ("events", review / "events.tsv"),
        ("updates", review / "update-choice/transitions.tsv"),
    ]:
        g = select(tsv(path), subjects, "person")
        check(
            g.groupby(["person", "task", "run"]).ngroups == 4 * len(subjects),
            "Incomplete transitions",
        )
        save_table(out / f"{name}.tsv", g)
    scripts = Path(__file__).parent
    for spec in ("schedule", "order", "rank", "updates"):
        cmd = (
            [
                scripts / "update_glmm.R",
                out / "updates.tsv",
                "behavior",
                out / "update.tsv",
            ]
            if spec == "updates"
            else [
                scripts / "stay_glmm.R",
                out / "events.tsv",
                out / spec,
                "behavior",
                spec,
            ]
        )
        with (out / f"{spec}.log").open("x") as log:
            run(["Rscript", "--vanilla", *cmd], stdout=log, stderr=log, check=True)


def summarize(frame, subjects, out, name):
    check(
        set(frame.model) == {"programmed", "count_rank"}, "Unexpected grouping schemes"
    )
    matrices = []
    stats = []
    for scheme, g in frame.groupby("model"):
        check(
            len(g) == 5 * len(subjects) and set(g.subject) == subjects,
            "Unexpected RSA cohort",
        )
        g = g.assign(pooled_average=(g.pooled_affective + g.pooled_informative) / 2)
        stats.append(summarize_rsa(g, scheme, "common"))
        for roi, region in g.groupby("roi"):
            for mode in ("independent", "pooled"):
                for i, j in np.ndindex(8, 8):
                    cells = region[f"{mode}_{i}_{j}"]
                    check(cells.between(-1.000001, 1.000001).all(), "Invalid cell")
                    matrices.append(
                        dict(
                            sample="common",
                            model=scheme,
                            roi=roi,
                            n=len(region),
                            mode=mode,
                            row=i,
                            col=j,
                            r=cells.mean(),
                        )
                    )
    for key, table in [
        ("rsa", pd.concat(stats)),
        ("trends", trends(frame)),
        ("cells", pd.DataFrame(matrices)),
    ]:
        check(table.n.eq(len(subjects)).all(), "Different samples across regions")
        save_table(out / f"{name}_{key}.tsv", table)


def expanded_one(job):
    sub, batch, expanded = job
    return participant(sub, batch, None, expanded)


def shared_roster(subjects, available, scores):
    """Apply observed six-run failures study-wide, retaining missing acquisitions."""
    validate(scores, sorted(available))
    support = scores.pivot(index=["subject", "roi"], columns="mode", values="coverage")
    check(support["pattern"].equals(support["mean"]), "Inconsistent six-run masks")
    passed = roster(scores[scores["mode"] == "pattern"])
    return subjects - (available - passed)


def rescore(job):
    batch, sub = job
    root = batch / "film24"
    fresh = score(batch, root, sub)
    old = tsv(root / f"{sub}.tsv")
    keys = ["roi", "mode"]
    for frame in (fresh, old):
        validate(frame, [sub])
    cols = ["coverage", "voxels", *MEASURES]
    np.testing.assert_allclose(
        fresh.sort_values(keys)[cols], old.sort_values(keys)[cols], atol=1e-7, rtol=0
    )
    return fresh


def main(review, original, out, workers, six_run_screen=None):
    ext = review / "extension21"
    all_rsa = tsv(ext / "paired/rsa_participants.tsv")
    subjects = roster(all_rsa.query("model=='programmed'"))
    check(
        len(subjects) == 20 and all_rsa.subject.nunique() == 21,
        "Review coverage before release",
    )
    out.mkdir(mode=0o700)
    if six_run_screen is not None:
        batch = six_run_screen
        available = set(json.loads((batch / "participants.json").read_text()))
        check(
            len(available) == 19 and available <= set(all_rsa.subject),
            "Unexpected roster",
        )
        # An excluded person may not even have enough voxels for scoring.
        # Recompute every eligible pair from checked maps, never a partial group table.
        pairs = sorted(subjects & available)
        check(len(pairs) == 18, "Check available pairs")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            scores = pd.concat(
                pool.map(rescore, [(batch, s) for s in pairs]), ignore_index=True
            )
        subjects = shared_roster(subjects, set(pairs), scores)
        check(
            len(subjects) == 19 and len(subjects & available) == 17,
            "Review six-run exclusions",
        )
        save_table(out / "guess.tsv", guess_summary(scores, subjects & available))
        print(
            "Study-wide six-run sensitivity:",
            len(subjects),
            "main,",
            len(subjects & available),
            "guessing",
            flush=True,
        )
    (out / "participants.json").write_text(json.dumps(sorted(subjects)))
    standard = select(all_rsa, subjects)
    main_task(review, original, out, subjects)
    for name in ("regions", "activation", "trends"):
        check(tsv(out / f"{name}.tsv").n.eq(len(subjects)).all(), "Inconsistent sample")
    summarize(standard, subjects, out, "standard")
    print("Standard RSA, activation and decoding complete", flush=True)
    jobs = [
        (s, batch, root)
        for batch, root in [(original, review / "film24"), (ext, ext / "film24")]
        for s in json.loads((batch / "participants.json").read_text())
        if s in subjects
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        future = pool.submit(models, review, out, subjects)
        expanded = pd.DataFrame(
            row for rows in pool.map(expanded_one, jobs) for row in rows
        )
        future.result()
    check(
        roster(expanded.query("model=='programmed'")) == subjects,
        "Changed anatomical support",
    )
    keys = ["subject", "model", "roi"]
    np.testing.assert_array_equal(
        standard.set_index(keys).sort_index().voxels,
        expanded.set_index(keys).sort_index().voxels,
    )
    summarize(expanded, subjects, out, "expanded")
    print("Behavior and expanded RSA complete", flush=True)


def guess_summary(frame, subjects):
    validate(frame, sorted(set(frame.subject)))
    retained = select(frame, subjects)
    # Stop on new coverage problems. Do not drop individual regions from the roster.
    check(
        retained.coverage.ge(0.5).all(),
        "Review six-run coverage before guessing release",
    )
    result = []
    for (mode, roi), g in retained.groupby(["mode", "roi"]):
        metrics = list(MEASURES)
        if mode == "pattern" and "gain_map_r" in g:
            metrics.append("gain_map_r")
        if mode == "mean" and "gain_response" in g:
            metrics.append("gain_response")
        for k in metrics:
            result.append(
                dict(
                    mode=mode,
                    roi=roi,
                    metric=k,
                    **interval(g[k], 0.5 if k == "held_out_auc" else 0),
                )
            )
    return pd.DataFrame(result)


def guessing(batch, exit_file, out):
    ids = set(json.loads((out / "participants.json").read_text()))
    available = set(json.loads((batch / "participants.json").read_text()))
    eligible = ids & available
    check(
        len(ids) == 20 and len(available) == 19 and len(eligible) >= 18,
        "Check study rosters",
    )
    print("Eligible complete guessing pairs", len(eligible), flush=True)
    root = batch / "film24"
    deadline = time.monotonic() + 96 * 3600
    last = 0
    while True:
        ended = exit_file.exists()
        if (root / "interim.tsv").exists():
            frame = tsv(root / "interim.tsv")
            complete = set(frame.subject)
            check(complete <= available, "Unexpected guessing ID")
            current = complete & eligible
            if len(current) > last and len(current) >= 2:
                table = guess_summary(frame, current)
                save_table(
                    out / "guess_qc.tsv", table.drop(columns=["p", "t", "low", "high"])
                )
                last = len(current)
                print("Eligible pairs scored", last, flush=True)
        if ended:
            check(
                exit_file.read_text().strip() == "0" and last == len(eligible),
                "Incomplete guessing results",
            )
            final = tsv(root / "private.tsv")
            check(set(final.subject) == available, "Unexpected final cohort")
            save_table(out / "guess.tsv", guess_summary(final, eligible))
            break
        check(time.monotonic() < deadline, "Timeout waiting for guessing scores")
        time.sleep(30)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument("--main", type=Path, nargs=2, metavar=("REVIEW", "ORIGINAL"))
    opt.add_argument("--guess", type=Path, nargs=2, metavar=("BATCH", "EXIT"))
    cli.add_argument("--six-run-screen", type=Path, metavar="BATCH")
    cli.add_argument("--workers", type=int, default=4)
    a = cli.parse_args()
    if a.main:
        main(*a.main, a.out, a.workers, a.six_run_screen)
    else:
        if a.six_run_screen:
            cli.error("--six-run-screen requires --main")
        guessing(*a.guess, a.out)
