"""Recompute task and magnitude contrasts on archived Z and final FILM maps."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from continuous import targets
from estimates import eligibility, grid_rois
from feat_queue import save_table
from feedback import check
from information_levels import add_frequency
from pilot import SOURCES
from regional import LEVELS, contrasts, film_levels

KEY = ["subject", "roi"]
METRICS = [
    "independent_affective",
    "independent_informative",
    "independent_difference",
    "independent_across",
    "diagonal_trend_affective",
    "diagonal_trend_informative",
    "diagonal_trend_difference",
]


def by_probability(events):
    """Use the decoder's programmed schedule, never ranks of the observed counts."""
    levels = np.rint(add_frequency(events).programmed * 10).astype(int)
    counts = pd.crosstab(events.run, levels).reindex(index=[1, 2], columns=LEVELS, fill_value=0)
    check(
        counts.values.sum() == len(events) and (counts.values > 0).all(),
        "Missing or invalid programmed level",
    )
    return events.assign(legacy_level=levels), counts


def participant(batch, maps, subject):
    job = batch / "jobs" / subject
    check(eligibility(job) == "ready", "Held participant")
    records = []

    def append(roi, model, act, ict):
        stats = contrasts(act, ict)
        check(np.isfinite(list(stats.values())).all(), "Undefined pattern correlation")
        records.append(dict(subject=subject, roi=roi, model=model, **stats))

    with np.load(maps / f"{subject}.npz") as data:
        for roi in SOURCES:
            # Map zero is the fixed-effects image; use only first-level runs here.
            append(
                roi,
                "archive",
                data["points"][1:, :, data[roi]],
                data["letters_other"][1:, :, data[roi]],
            )

    folder = batch / "feat-lsa" / subject
    with np.load(batch / "first-level/results" / subject / "grid.npz") as grid:
        size = len(grid["indices"])
        act = film_levels(folder, "affective", targets(batch, subject, "affective"), size)
        events = targets(batch, subject, "informative")
        scheduled, counts = by_probability(events)
        for model, table in [("count_rank", events), ("programmed", scheduled)]:
            ict = film_levels(folder, "informative", table, size)
            for roi in grid_rois(grid):
                append(roi, model, act[:, :, grid[roi]], ict[:, :, grid[roi]])
    return records, counts.to_numpy()


def verify(rows, model, original, metrics):
    observed = rows[rows.model == model].set_index(KEY).sort_index()
    expected = original.set_index(KEY).sort_index()
    check(
        observed.index.is_unique and observed.index.equals(expected.index),
        f"Participant/ROI mismatch for {model}",
    )
    np.testing.assert_allclose(observed[metrics], expected[metrics], rtol=0, atol=1e-10)


def run(batch, maps, replay, out):
    subjects = json.loads((batch / "participants.json").read_text())
    check(len(set(subjects)) == len(subjects), "Duplicated participant")
    records, counts = zip(*(participant(batch, maps, s) for s in subjects), strict=True)
    rows = pd.DataFrame([r for person in records for r in person])
    original = pd.read_csv(replay / "participants.tsv", sep="\t")
    original = original.query("model=='letters_other' & mask=='notebook' & method=='separate'")
    original = original.rename(
        columns=dict(
            act="independent_affective",
            ict="independent_informative",
            across="independent_across",
            difference="independent_difference",
        )
    )
    verify(rows, "archive", original, METRICS[:4])
    reference = pd.read_csv(batch / "regional/rsa.tsv", sep="\t").query("method=='film'")
    verify(rows, "count_rank", reference, METRICS)
    verify(
        rows,
        "programmed",
        reference,
        ["diagonal_trend_affective"] + [f"match_affective_{i}" for i in LEVELS],
    )
    print("Programmed trial counts per run (minimum, median, maximum):")
    print(np.percentile(np.vstack(counts), [0, 50, 100], axis=0))
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    save_table(out / "matched_rsa.tsv", rows)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["batch", "maps", "replay", "out"]:
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
