"""Score new FILM fits as they finish, retaining the original cohort as a reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from coverage_transfer import regional_differences
from feat_queue import save_table
from feedback import TASKS, check
from film_motion_transfer import SCORES, analyze
from manuscript_stats import interval, tsv, REGIONS
from review_rsa import participant, VISUAL

MODELS = {"standard": "feat-lsa", "motion24": "film24"}


def aggregate(rsa, scores, motion):
    """Require exact participant, model and direction matches, including partial masks."""
    subjects = motion.set_index("subject", verify_integrity=True)
    check(
        (
            subjects.lower_motion == (subjects.max_frames_over_half_mm / 326 <= 0.2)
        ).all(),
        "Inconsistent motion screen",
    )
    keys = ["subject", "roi", "model"]
    for frame, fields, levels in [
        (rsa, keys, [subjects.index, (*REGIONS, VISUAL), ["programmed", "count_rank"]]),
        (
            scores,
            keys + ["train"],
            [subjects.index, REGIONS, list(MODELS), [*TASKS, "both"]],
        ),
    ]:
        expected = pd.MultiIndex.from_product(levels).sort_values()
        actual = frame.set_index(fields, verify_integrity=True).sort_index()
        check(actual.index.equals(expected), "Incomplete cohort or unexpected key")
    check(np.isfinite(scores[SCORES]).all().all(), "Missing transfer")
    np.testing.assert_allclose(
        scores.programmed - scores.shift_pp, scores.programmed_minus_shift
    )
    by_direction = scores.pivot(index=keys, columns="train", values=SCORES)
    for col in SCORES:
        d = by_direction[col]
        np.testing.assert_allclose(
            d.both, (d.affective + d.informative) / 2, atol=1e-10
        )
    anatomy = rsa.query("model=='programmed' and roi=='anterior'")[
        ["subject", "coverage"]
    ]
    check(anatomy.coverage.between(0, 1, inclusive="right").all(), "Invalid coverage")
    anterior = scores.query("roi=='anterior'").merge(anatomy, validate="many_to_one")
    regions, similarity = [], []
    for sample, ids in [
        ("all", subjects.index),
        ("lower_motion", subjects.index[subjects.lower_motion]),
    ]:
        a = anterior[anterior.subject.isin(ids)]
        b = scores[scores.subject.isin(ids)]
        regions.append(regional_differences(a, b).assign(sample=sample))
        for (model, roi), group in rsa[rsa.subject.isin(ids)].groupby(["model", "roi"]):
            for cutoff in [0.8, 0.5, 0.0] if roi == "anterior" else [0.0]:
                rows = group[group.coverage >= cutoff]
                for metric in (
                    "independent_difference",
                    "independent_average",
                    "pooled_difference",
                ):
                    similarity.append(
                        dict(
                            sample=sample,
                            model=model,
                            roi=roi,
                            cutoff=cutoff,
                            metric=metric,
                            **interval(rows[metric]),
                        )
                    )
    return pd.concat(regions, ignore_index=True), pd.DataFrame(similarity)


def existing(review):
    rsa = tsv(review / "rsa2/participants.tsv").query("model != 'archive'")
    frame = tsv(review / "motion-transfer/participants.tsv")
    other = frame.query("roi != 'anterior' and model != 'motion24_minus_standard'")
    a = tsv(review / "coverage-transfer/participants.tsv").assign(roi="anterior")
    check(set(a.subject) == set(other.subject), "Missing re-extracted anterior scores")
    scores = pd.concat([other, a[other.columns]], ignore_index=True)
    motion = tsv(review.parent.parent / "cross-task/motion.tsv")
    return rsa, scores, motion


def score(batch, sub, model):
    if model == "rsa":
        return pd.DataFrame(participant(sub, batch, None))
    return analyze(batch, batch / "film24", sub, model == "motion24").assign(
        model=model
    )


def watch(batch, extra, exit_file, out):
    waiting = {(s, m) for s in extra for m in [*MODELS, "rsa"]}
    active, results = {}, {}
    deadline = time.monotonic() + 48 * 3600
    with ProcessPoolExecutor(4) as pool:
        while waiting or active:
            for s, m in sorted(waiting.copy()):
                folder = batch / MODELS.get(m, "feat-lsa") / s
                if all(
                    (folder / f"{t}_{i}.feat/checked.json").is_file()
                    for t in TASKS
                    for i in (1, 2)
                ):
                    print(time.ctime(), "scoring", s, m, flush=True)
                    active[s, m] = pool.submit(score, batch, s, m)
                    waiting.remove((s, m))
            for key, future in list(active.items()):
                if future.done():
                    results[key] = future.result()
                    save_table(out / f"{key[0]}_{key[1]}.tsv", results[key])
                    del active[key]
            if exit_file.exists():
                check(exit_file.read_text().strip() == "0", "Upstream FILM failed")
            check(time.monotonic() < deadline, "FILM scoring timeout")
            if waiting or active:
                time.sleep(15)
    return results


def run(review, batch, exit_file, out):
    rsa, scores, motion = existing(review)
    extra = json.loads((batch / "participants.json").read_text())
    check(
        len(motion) == 19
        and len(set(extra)) == len(extra) == 2
        and set(motion.subject).isdisjoint(extra),
        "Not a disjoint extension",
    )
    out.mkdir(mode=0o700)
    original, _ = aggregate(rsa, scores, motion)
    save_table(out / "original.tsv", original)
    additional = []
    for s in extra:
        audit = json.loads((batch / "first-level/results" / s / "qc.json").read_text())
        runs = audit["runs"]
        check(len(runs) == 4, "Incomplete motion audit")
        worst = max(row["frames_over_half_mm"] for row in runs.values())
        additional.append(
            dict(
                subject=s,
                max_frames_over_half_mm=worst,
                lower_motion=worst / 326 <= 0.2,
            )
        )
    qc = pd.concat(
        [
            motion[["subject", "max_frames_over_half_mm", "lower_motion"]],
            pd.DataFrame(additional),
        ],
        ignore_index=True,
    )
    results = watch(batch, extra, exit_file, out)
    rsa = pd.concat([rsa, *[results[s, "rsa"] for s in extra]], ignore_index=True)
    scores = pd.concat(
        [scores, *[results[s, m] for s in extra for m in MODELS]], ignore_index=True
    )
    regions, similarity = aggregate(rsa, scores, qc)
    for name, table in [
        ("motion", qc),
        ("rsa_participants", rsa),
        ("transfer_participants", scores),
        ("rsa_summary", similarity),
        ("regions", regions),
    ]:
        save_table(out / f"{name}.tsv", table)
    print(regions.query("contrast=='ventral_minus_anterior'").to_string(index=False))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("review", "batch", "exit_file", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
