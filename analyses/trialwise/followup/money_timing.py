"""Check the archived timing equations without inferring screen content from timing."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.io import loadmat
from cohorts import groups
from study import put


def audit(d):
    count = [23, 12, 6, 3, 1]
    good = d.lapse == 0
    latency = d.feedback_onset - d.decisionphase_onset - d.ISI
    window = d.decisionphase_onset.diff().shift(-1) - d.ISI - d.ITI
    errors = (latency[good] - 1.5).abs()
    gaps = (window[:-1] - 2.25).abs()
    duration = (d.decisionphase_onset.shift(-1) - d.feedback_onset - d.ITI)[
        good
    ].dropna()
    return dict(
        iti=np.allclose(np.sort(d.ITI), np.repeat(np.arange(5) * 1.75 + 4, count)),
        isi=np.allclose(np.sort(d.ISI), np.repeat(np.arange(5) * 1.5 + 3, count)),
        n_latency=len(errors),
        n_gaps=len(gaps),
        n_durations=len(duration),
        max_latency=errors.max(),
        max_gap=gaps.max(),
        median_duration=duration.median(),
        max_duration_error=(duration - 0.75).abs().max(),
        missed_neutral=((~good) & d.outcome.eq(2)).sum(),
    )


def main():
    b = Path(os.environ["BEHAV"])
    records = []
    for s in groups()["paired"]:
        n = s[4:]
        for i in (1, 2):
            data = loadmat(b / n / f"{n}_GuessingGame{i}.mat", simplify_cells=True)[
                "data"
            ]
            records.append(audit(pd.DataFrame(data)))
    a = pd.DataFrame(records)
    totals = a[
        ["iti", "isi", "n_latency", "n_gaps", "n_durations", "missed_neutral"]
    ].sum()
    put(
        "timing",
        [
            dict(
                runs=len(a),
                **totals.to_dict(),
                max_latency=a.max_latency.max(),
                max_gap=a.max_gap.max(),
                max_duration_error=a.max_duration_error.max(),
                min_run_median=a.median_duration.min(),
                max_run_median=a.median_duration.max(),
            )
        ],
    )


if __name__ == "__main__":
    main()
