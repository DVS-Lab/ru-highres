"""Provenance gate for the three-outcome analysis; no first-level refits."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import nibabel as nib
import pandas as pd
from scipy.io import loadmat
from money_audit import inspect_run
from money_timing import audit
from feedback import check
from prepare import js, digest
from guess_film import events, patterns
from pilot import voxels
from visual_control import trial_rows
from observer_card import observer, adjacent
from study import A, ICT, REGS, put
from manuscript_stats import tsv
from cohorts import groups
from value_data import OUT, W, G, CARD, BEHAV, monetary_rows, save


def check_person(s):
    f = W / "cache" / s
    d = tsv(CARD / "trials.tsv")
    d = d[d.subject == s]
    paths = []
    base = BEHAV / s[4:]
    for task in (A, ICT):
        frame = d[d.task == task]
        files = sorted(base.glob(f"{s[4:]}_{task[:3]}feedback_*.mat"))
        check(len(files) == 2, "main logs")
        paths.extend(files)
        for i, file in enumerate(files, 1):
            raw = loadmat(file, simplify_cells=True)["data"]
            a = frame[frame.run == i]
            check(len(raw) == 40, "schedule")
            z = tsv(f / f"{task}_{i}.tsv")
            np.testing.assert_array_equal(a.trial, z.trial)
            np.testing.assert_allclose(
                adjacent(a).stay_next, a.stay_next, equal_nan=True
            )
            hits = [(j, r) for j, r in enumerate(raw, 1) if r["deckchoice"]]
            np.testing.assert_array_equal([j for j, r in hits], a.trial)
            for (j, r), row in zip(hits, a.itertuples(), strict=True):
                check(
                    np.array_equal(r["deckorder"], [1, 2, 3])
                    and row.deck == r["deckchoice"]
                    and str(row.outcome) == str(r["choice"])
                    and abs(row.onset - r["feedback_onset"]) <= 0.001,
                    "main labels",
                )
        if task == ICT:
            obs = observer(frame)
            np.testing.assert_allclose(obs.revision, frame.shift_pp)
            np.testing.assert_allclose(obs.forecast, frame.p_prior)
    results = []
    cards = []
    if s in groups()["paired"]:
        src = js(G / "sources.json")[s]
        folder = Path(src["model"]) / s
        ref = nib.load(folder / "affective_1.feat/mask.nii.gz")
        grid = np.load(f / "regions.npz")
        ij = np.rint(grid["xyz"] / ref.header.get_zooms()[:3]).astype(int)
        check(
            (np.diff(np.ravel_multi_index(tuple(ij.T), ref.shape)) > 0).all(),
            "voxel order",
        )
        shared = np.ones(len(ij), bool)
        for game in (A, ICT, "card"):
            for i in (1, 2):
                k = f"{game}_{i}"
                run = (G / "film24" / s if game == "card" else folder) / (k + ".feat")
                paths.extend([run / "trials.tsv", run / "checked.json"])
                check(js(run / "checked.json")["realignment_terms"] == 24, "motion")
                for key in ("mask", "mean_func", "stats/sigmasquareds"):
                    path = run / (key + ".nii.gz")
                    paths.append(path)
                    shared &= voxels(path, ref)[tuple(ij.T)] > 0
                if game != "card":
                    check(shared.all(), "main support")
                    trial_rows(run / "trials.tsv", d[(d.task == game) & (d.run == i)])
                    arr = np.load(f / (k + "_24.npy"))
                    # Check the registered order independently against first/last native maps.
                    np.testing.assert_allclose(
                        patterns(run, tuple(ij.T), ref, [1, len(arr)]),
                        arr[[0, -1]],
                        atol=1e-4,
                        rtol=1e-5,
                    )
        coverage = tsv(CARD / "coverage.tsv")
        for roi in REGS:
            nr = grid[roi][shared].sum()
            z = coverage[(coverage.subject == s) & (coverage.roi == roi)]
            check(
                len(z) == 2
                and (z.n == nr).all()
                and nr >= 20
                and (roi == "V1V2" or z.fraction.min() >= 0.5),
                "coverage",
            )
        for i in (1, 2):
            srcfile = base / f"{s[4:]}_GuessingGame{i}.mat"
            raw = pd.DataFrame(loadmat(srcfile, simplify_cells=True)["data"])
            ev = (
                G
                / "jobs"
                / s
                / "pilot/input"
                / s
                / "func"
                / f"{s}_task-card_run-{i:02}_events.tsv"
            )
            paths.extend([srcfile, ev])
            rawhit = events(raw, tsv(ev), i).dropna(subset=["outcome"])
            run = G / "film24" / s / f"card_{i}.feat"
            a = monetary_rows(s, i)
            keys = ["trial", "outcome", "ishigh", "RT", "onset", "choice_onset"]
            np.testing.assert_allclose(rawhit[keys], a[keys], atol=0.0001, rtol=0)
            np.testing.assert_array_equal(a.pe, np.arange(1, len(a) + 1))
            with np.load(CARD / "people" / s / f"card_{i}.npz") as b:
                np.testing.assert_array_equal(b["shared"], shared)
                np.testing.assert_allclose(
                    patterns(run, tuple(ij[shared].T), ref, a.pe), b["maps"], atol=1e-7
                )
            paths.extend(run / "stats" / f"pe{j}.nii.gz" for j in a.pe)
            row, _ = inspect_run((s, i))
            timing = audit(raw)
            # Misses can retain the scheduled outcome in the log, never in PE rows.
            check(
                not (row["mismatch"] or row["invalid"])
                and row["film_match"]
                and timing["iti"]
                and timing["isi"]
                and set(a.trial).isdisjoint(raw.index[raw.lapse != 0] + 1),
                "log check",
            )
            for k in ("gain", "neutral", "loss"):
                evfile = (
                    BEHAV / "EV_files_GuessingGame" / s[4:] / f"run{i}" / (k + ".txt")
                )
                if evfile.exists():
                    paths.append(evfile)
                    check(row[k + "_match"], "EV")
            results.append(dict(**row, **timing))
            cards.append(
                a.assign(subject=s, digit=raw.loc[raw.lapse.eq(0), "cardvalue"].values)
            )
    return cards, results, [(digest(p), p) for p in paths]


def main():
    ids = groups()["main"]
    data = tsv(CARD / "trials.tsv")
    check(
        set(ids) == set(data.subject)
        and len(data) == 2932
        and data.groupby("task").stay_next.count().loc[[A, ICT]].tolist()
        == [1393, 1376],
        "census",
    )
    for name, h in js(W / "analysis_inputs_hashes.json").items():
        check(digest(Path(name)) == h, "prior cache changed")
    with ProcessPoolExecutor(4) as pool:
        cards, rows, hashes = zip(*pool.map(check_person, ids))
    x = pd.concat(sum(cards, []), ignore_index=True)
    check(
        x.outcome.value_counts().loc[[3, 2, 1]].tolist() == [467, 470, 463]
        and x.groupby("trial").outcome.nunique().eq(1).sum() == 45,
        "schedule",
    )
    save("cards", x)
    with (OUT / "events.sha256").open("x") as stream:
        for h, p in sum(hashes, []):
            print(h, p, sep="  ", file=stream)
    z = pd.DataFrame(sum(rows, []))
    put(
        "verified",
        [
            dict(
                scheduled=3040,
                delivered=len(data),
                runs=len(z),
                **{
                    k: v.max()
                    if k.startswith("max_")
                    else v.mean()
                    if k == "median_duration"
                    else v.sum()
                    for k, v in z.items()
                },
            )
        ],
    )
    print("Verified", len(x), len(data))


if __name__ == "__main__":
    main()
