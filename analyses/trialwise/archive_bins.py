"""Identify which archived labels entered the two informative FEAT variants."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from archived_design import setting
from feedback import check, trials


def programmed(deck, letter):
    # DualExchangeTask.m: most to least frequent (16, 12, 8, 4 cards).
    order = {1: "DKXZ", 2: "ZDKX", 3: "XZDK"}
    return 4 - order[deck].index(letter)


def ev_bins(folder, ev, run, suffix):
    path = folder / f"L1_task-inf_model-03_run-{run:02}{suffix}.feat/design.fsf"
    design = path.read_text()
    events = []
    for level in range(1, 5):
        name = setting(design, f"fmri(custom{level})")
        relative = Path(name.split("/EVfiles/")[-1])
        check(relative.parts[0] == folder.name and ".." not in relative.parts, "Unexpected EV path")
        values = np.loadtxt(ev.parent / relative, ndmin=2)
        check(values.shape[1] == 3 and np.allclose(values[:, 1:], 1), "Check duration or amplitude")
        events.extend((x, level) for x in values[:, 0])
    return np.array(sorted(events)).T


def audit(project, folder):
    ev = project / "EVfiles" / folder.name
    trials_df = trials(ev, "informative", archive=True)
    for run in (1, 2):
        rows = trials_df[(trials_df.run == run) & trials_df.outcome.notna()]
        obj = np.array([programmed(t.deck, t.outcome) for t in rows.itertuples()])
        for suffix, name in (("", "obj"), ("_subj", "subj")):
            raw = pd.read_csv(ev / f"quartile_{name}_run{run}.tsv", sep="\t")
            labels = raw[raw.trial_type.str.startswith("feedback")].sort_values("onset")
            times, bins = ev_bins(folder, ev, run, suffix)
            for table in (labels, rows):
                check(
                    len(times) == len(table)
                    and np.allclose(table.onset, times, rtol=0, atol=0.001),
                    "Unaligned informative feedback",
                )
            mismatch = obj != bins
            yield dict(
                subject=folder.name,
                run=run,
                source_table=name,
                outcomes=len(rows),
                table_errors=np.sum(labels.trial_type.str[-1].astype(int).to_numpy() != bins),
                programmed_errors=mismatch.sum(),
                deck3_k_errors=np.sum(
                    (rows.deck.to_numpy() == 3) & (rows.outcome.to_numpy() == "K") & mismatch
                ),
                subjective_errors=np.sum(rows.legacy_level.to_numpy() != bins),
            )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    folders = sorted((args.project / "derivatives/fsl").glob("sub-*"))
    check(len(folders) == 19, "Check historical cohort")
    pd.DataFrame(row for folder in folders for row in audit(args.project, folder)).to_csv(
        args.out, index=False, sep="\t", mode="x"
    )
