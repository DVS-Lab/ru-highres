"""Check independent task clocks and original DICOM indices, without reading pixel data."""

import os
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from audit_missing import relative_start, scan_clock
from source_audit import files, header
from prepare import js, digest
from feedback import check
from recover_single import build_events
from guess_film import events
from pilot import responses


def windows(index, d, tr=2.0):
    check(np.all(np.diff(index) > 0) and index[0] >= 1, "Repeated or reversed frames")
    times = tr * np.arange(272)
    kept = np.isin(np.arange(1, 273), index)
    h = d[d.lapse == 0]
    before = h.feedback_onset.values[:, None]
    valid = ~np.any((times >= before) & (times < before + 10) & ~kept, axis=1)
    full = ~np.any(
        (times >= h.decisionphase_onset.values[:, None])
        & (times < before + 12)
        & ~kept,
        axis=1,
    )
    fb = responses(times, h.feedback_onset, np.full(len(h), 0.75))
    choice = responses(times, h.decisionphase_onset, h.RT + 0.5).sum(1)
    x = np.column_stack([fb, choice, np.ones(len(times))])
    a = np.linalg.pinv(x.T @ x).diagonal()[: len(h)]
    b = np.linalg.pinv(x[kept].T @ x[kept]).diagonal()[: len(h)]
    return dict(
        full10=int(valid.sum()),
        full12=int(full.sum()),
        win=sum(h.outcome.values[valid] == 3),
        loss=sum(h.outcome.values[valid] == 1),
        rank=int(np.linalg.matrix_rank(x[kept])),
        cols=x.shape[1],
        inflation_median=np.median(b / a),
        inflation_max=np.max(b / a),
    )


def main():
    t, o, prev, b, legacy = [
        Path(os.environ[k]) for k in ["T2", "O", "PREV", "BEHAV", "OLD"]
    ]
    incomplete = os.environ["MISSING_LABEL"]
    solo = os.environ["SUB"][4:]
    records = []
    for n in [solo, incomplete] + [s[4:] for s in js(prev / "eligible.json")]:
        root = t / (os.environ["RU_DICOM_PREFIX"] + n)
        logs = sorted(
            relative_start(loadmat(f, simplify_cells=True))
            for f in (b / n).glob(n + "_*feedback_*.mat")
        )
        check(len(logs) == 4, "Need four main logs")
        images = []
        for p in root.glob("*/*"):
            if (
                not p.is_dir()
                or "bold" not in p.name.lower()
                or "regist" in p.name.lower()
            ):
                continue
            fs = files(p)
            first = header(fs[0])
            last = header(fs[-1])
            check(int(first.InstanceNumber) == 1, "Missing start anchor")
            span = int(last.InstanceNumber) - 1
            duration = scan_clock(last) - scan_clock(first) + span * 2
            images.append(
                (int(first.SeriesNumber), scan_clock(first) + 2, duration / span, fs)
            )
        images.sort()
        if len(images) not in (5, 6):
            print("Review extra series", len(images))
            continue
        starts = np.array([x[1] for x in images])
        offset = np.median(starts[:4] - logs)
        anchors = starts[:4] - np.array(logs) - offset
        cards = []
        for i in [1, 2]:
            f = b / n / f"{n}_GuessingGame{i}.mat"
            alt = legacy.parent / "Behavior" / n / f.name
            cards.append(loadmat(f, simplify_cells=True))
            if alt.exists():
                check(digest(f) == digest(alt), "Behavior copy conflict")
        all_logs = logs + list(map(relative_start, cards))
        cost = abs(starts[:, None] - np.array(all_logs)[None, :] - offset)
        _, assigned = linear_sum_assignment(cost)
        for k, (num, start, tr, fs) in enumerate(images[4:]):
            i = k + 1
            d = pd.DataFrame(cards[k]["data"])
            row = dict(
                subject=n,
                run=i,
                series=num,
                count=len(fs),
                tr=tr,
                anchor_max=np.max(abs(anchors)),
                residual=start - offset - all_logs[4 + k],
                next_best=np.sort(cost[4 + k])[1],
                assigned=assigned[4 + k] == 4 + k,
                first=d.decisionphase_onset.min(),
                last=d.feedback_onset.max(),
            )
            if n == incomplete:
                alltags = [header(f) for f in fs]
                check(
                    len({ds.SeriesInstanceUID for ds in alltags}) == 1, "Mixed series"
                )
                ix = np.array(sorted(int(ds.InstanceNumber) for ds in alltags))
                check(ix[-1] == 272, "Coverage")
                row.update(
                    longest=max(
                        map(len, np.split(ix, np.where(np.diff(ix) > 1)[0] + 1))
                    )
                )
                row.update(windows(ix, d))
                ev = build_events(d)
                events(d, ev, i)
                for code in ("gain", "loss", "neutral", "lapse", "choice"):
                    expected = np.loadtxt(
                        b / "EV_files_GuessingGame" / n / f"run{i}" / (code + ".txt"),
                        ndmin=2,
                    )
                    sel = ev.trial_type.eq("missed_trial" if code == "lapse" else code)
                    np.testing.assert_allclose(
                        ev.loc[sel, "onset"], expected[:, 0], rtol=0, atol=1e-4
                    )
                row["slope_adjusted"] = windows(ix, d, tr)["full10"]
            records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(o / "clock.tsv", index=False, sep="\t")
    print(
        "Assignments",
        Counter(table.assigned),
        "max absolute residual",
        table.residual.abs().max(),
        "TR range",
        table.tr.min(),
        table.tr.max(),
        flush=True,
    )
    print(
        table[table.subject == incomplete]
        .drop(columns="subject")
        .round(3)
        .T.to_string()
    )


if __name__ == "__main__":
    main()
