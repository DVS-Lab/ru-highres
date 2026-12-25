"""Check retained observations without consulting estimated reward effects."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from gap_stage import cohort, paths
from gap_estimate import motion_design
from manuscript_stats import tsv
from feedback import check
from pilot import MOTION
from prepare import js
from study import REGS


def intact(ix, onset, offset=0.97):
    t = np.arange(272) * 2 + offset
    windows = (t >= onset[:, None]) & (t < onset[:, None] + 10)
    return windows[:, ix].sum(1) == 5


def check_runs(s):
    o, _, _, _, w = paths()
    job = o / "jobs" / s
    folder = job / "derivatives" / s / "func"
    frames = js(job / "spatial-only.json")["indices"]
    cov = tsv(Path(os.environ["N"]) / "coverage_recheck.tsv")
    grid = np.load(w / "cache" / s / "regions.npz")
    support = np.ones(len(grid["xyz"]), bool)
    logs = []
    for i, indices in enumerate(frames, 1):
        ix = np.array(indices)
        data = tsv(folder / f"{s}_task-card_run-{i:02}_desc-confounds_timeseries.tsv")
        ev = tsv(job / f"labels{i}.tsv").dropna(subset=["outcome"])
        fd = motion_design(data[MOTION].values, ix)[1]
        lag = np.diff(ix, prepend=-1)
        net = fd * lag
        current = np.load(o / "estimates" / s / f"replay_nominal{i}.npz")
        nonflat = current["maps"].std(0) > 0
        support &= current["ok"] & nonflat
        check(np.all(nonflat[current["ok"]]), "Flat voxel in fitted support")
        row = dict(
            subject=s,
            run=i,
            n=len(ix),
            gaps=sum(lag > 1),
            max_gap=lag.max() - 1,
            net_fd=net.mean(),
            mean_fd=fd.mean(),
            bad=sum(net > 0.5),
            rate=np.mean(net > 0.5),
            peak_jump=net[lag > 1].max(),
        )
        for j, label in enumerate(["loss", "neutral", "gain"], 1):
            on = ev[ev.outcome == j].onset.values
            row[label] = len(on)
            row[label + "_start"] = intact(ix, on, 0.0).sum()
            row[label + "_mid"] = intact(ix, on).sum()
        logs.append(row)
    for roi in REGS:
        den = cov[(cov.subject == s) & (cov.roi == roi)].total.unique()
        if roi != "V1V2":
            check(len(den) == 1 and den[0] >= grid[roi].sum(), "ROI denominator")
            for v in logs:
                v[roi] = sum(support & grid[roi]) / den[0]
        else:
            for v in logs:
                v[roi] = sum(support & grid[roi])
    return logs


def main():
    o, *_ = paths()
    sheet = Image.new("RGB", (1024, 1056))
    for j, s in enumerate(cohort()):
        for k in [1, 2]:
            im = Image.open(o / "estimates" / s / f"overlay{k}.png")
            sheet.paste(im.resize((512, 352)), ((k - 1) * 512, j * 352))
    sheet.save(o / "overlays.jpg", quality=94)
    z = pd.DataFrame(sum(map(check_runs, cohort()), []))
    print(z.round(4).to_string(index=False))
    z.to_csv(o / "support_check.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
