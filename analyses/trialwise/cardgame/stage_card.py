"""Audit pre-existing unsmoothed estimates and restrict to shared support."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.io import loadmat
from PIL import Image
from nibabel.processing import resample_from_to
from archived_design import vest
from feedback import check
from guess_film import patterns, events
from pilot import nuisance, voxels
from manuscript_stats import tsv
from prepare import js, digest
from study import roots, check_main, REGS, put


def panel(t1, mean, ij, grid):
    rows = []
    for roi in ("ventral", "anterior"):
        c = ij[grid[roi]]
        k = int(np.bincount(c[:, 2]).argmax())
        m = np.zeros(mean.shape, bool)
        m[tuple(c.T)] = True
        x, y, _ = np.rint(c.mean(0)).astype(int)
        x, y = np.clip([x, y], [32, 22], np.array(mean.shape[:2]) - [32, 22])
        box = np.s_[x - 32 : x + 32, y - 22 : y + 22, k]
        ims = []
        for v in [t1, mean]:
            b = v[box].T[::-1]
            pix = np.clip(215 * b / np.percentile(b, 97), 0, 255)
            rgb = np.repeat(pix[:, :, None], 3, axis=2)
            rgb[m[box].T[::-1], 1] = 255
            ims.append(rgb)
        rows.append(np.hstack(ims))
    return np.vstack(rows).astype("uint8")


def stage(s):
    o, w, g, h = roots()
    out = o / "people" / s
    out.mkdir(exist_ok=True)
    f = w / "cache" / s
    grid = np.load(f / "regions.npz")
    source = js(g / "sources.json")[s]
    ref = nib.load(Path(source["model"]) / s / "affective_1.feat/mask.nii.gz")
    ij = np.rint(grid["xyz"] / ref.header.get_zooms()[:3]).astype(int)
    idx = tuple(ij.T)
    orig = Path(source["batch"]) / "jobs" / s / "derivatives" / s / "anat"
    anat = nib.load(orig / f"{s}_desc-preproc_T1w.nii.gz")
    t1 = resample_from_to(anat, ref, order=1).get_fdata(dtype=np.float32)
    j = g / "jobs" / s
    raw = j / "pilot/input" / s / "func"
    der = j / "derivatives" / s
    qc = js(j / "checks.json")
    shared = np.ones(len(ij), bool)
    cov = tsv(Path(os.environ["N"]) / "coverage_recheck.tsv")
    cov = cov[(cov.subject == s) & (cov.run == "six")].set_index("roi")
    for i in (1, 2):
        run = g / "film24" / s / f"card_{i}.feat"
        for key in ["mask", "mean_func", "stats/sigmasquareds"]:
            shared &= voxels(run / (key + ".nii.gz"), ref)[idx] > 0
    rows = []
    checksums = {}
    for i in (1, 2):
        stem = f"{s}_task-card_run-{i:02}"
        run = g / "film24" / s / f"card_{i}.feat"
        tag = js(run / "checked.json")
        info = js(raw / (stem + "_bold.json"))
        meta = js(der / "func" / (stem + "_space-T1w_desc-preproc_bold.json"))
        desc = (der / "figures" / (stem + "_desc-summary_bold.html")).read_text()
        obj = nib.load(raw / (stem + "_bold.nii.gz"))
        check(
            obj.shape == (128, 128, 30, 272)
            and info["PhaseEncodingDirection"] == "j-"
            and np.isclose(info["EchoTime"], 0.028)
            and np.isclose(info["TotalReadoutTime"], 0.0438149)
            and meta["RepetitionTime"] == 2
            and meta["SliceTimingCorrected"]
            and "directly measured B0" in desc
            and "greLong" in info["B0FieldSource"],
            "Card acquisition",
        )
        check(
            tag["realignment_terms"] == 24
            and tag["volumes"] == 272
            and tag["frames_over_half_mm"] <= 54,
            "QC",
        )
        ev = tsv(run / "trials.tsv")
        mat = Path(os.environ["BEHAV"]) / s[4:] / f"{s[4:]}_GuessingGame{i}.mat"
        data = loadmat(mat, simplify_cells=True)
        check(540 < data["run_time"] < 546, "Short source")
        full = events(pd.DataFrame(data["data"]), tsv(raw / (stem + "_events.tsv")), i)
        hits = full.dropna(subset=["outcome"])
        np.testing.assert_allclose(
            hits[["trial", "outcome", "onset", "ishigh", "RT"]],
            ev[["trial", "outcome", "onset", "ishigh", "RT"]],
        )
        np.testing.assert_array_equal(ev.pe, 1 + np.arange(len(ev)))
        check(min(sum(ev.outcome == c) for c in (1, 3)) >= 5, "Class balance")
        x = vest(run / "design.mat")
        check(np.linalg.matrix_rank(x) == x.shape[1], "rank")
        mean = voxels(run / "mean_func.nii.gz", ref)
        panel_img = panel(t1, mean, ij, grid)
        Image.fromarray(panel_img).save(out / f"overlay{i}.png")
        src = run / "filtered_func_data.nii.gz"
        image = nib.load(src)
        np.testing.assert_allclose(image.affine, ref.affine, atol=1e-4)
        y = image.get_fdata(dtype=np.float32)[idx].T[:, shared]
        y = (y - y.mean(0)) * 100 / mean[idx][shared]
        maps = patterns(run, tuple(ij[shared].T), ref, ev.pe)
        check(np.isfinite(maps).all() and np.isfinite(y).all(), "finite")
        np.savez(
            out / f"card_{i}.npz",
            x=x,
            maps=maps,
            y=y.astype("f4"),
            start=meta["StartTime"],
            shared=shared,
        )
        _, fd, _ = nuisance(
            der / "func" / (stem + "_desc-confounds_timeseries.tsv"), volumes=272
        )
        for roi in REGS:
            m = grid[roi][shared]
            total = (
                cov.loc[roi, "total"]
                if roi != "V1V2"
                else grid[roi].sum() / min(a[roi] for a in js(f / "done.json"))
            )
            fraction = m.sum() / total
            check(m.sum() >= 20 and (roi == "V1V2" or fraction >= 0.5), "Coverage")
            rows.append(
                dict(
                    subject=s,
                    run=i,
                    roi=roi,
                    n=m.sum(),
                    fraction=fraction,
                    tsnr=np.median(100 / y[:, m].std(0)),
                    fd=np.mean(fd),
                    bad=tag["frames_over_half_mm"],
                    losses=sum(ev.outcome == 1),
                    gains=sum(ev.outcome == 3),
                    missed=45 - len(ev),
                    condition=np.linalg.cond(x),
                    dof=tag["dof"],
                    shift95=qc["runs"][stem[8:]]["shift_mm_p50_p95"][1],
                )
            )
        for p in [
            mat,
            run / "trials.tsv",
            run / "design.mat",
            run / "checked.json",
            src,
            *[run / "stats" / f"pe{v}.nii.gz" for v in ev.pe],
        ]:
            checksums[str(p)] = digest(p)
    (out / "checksums.json").write_text(json.dumps(checksums))
    return rows


def main():
    o, w, g, h = roots()
    for key, val in js(w / "analysis_inputs_hashes.json").items():
        check(digest(Path(key)) == val, "Frozen input changed")
    baseline = check_main()
    ids = [s for s in baseline.index if s in js(g / "participants.json")]
    with ProcessPoolExecutor(5) as pool:
        rows = pd.DataFrame(sum(pool.map(stage, ids), []))
    rows.to_csv(o / "coverage.tsv", sep="\t", index=False)
    put(
        "support",
        rows.drop(columns=["subject", "run"])
        .groupby("roi")
        .agg(["min", "mean", "max"])
        .stack(level=0, future_stack=True)
        .reset_index(),
    )
    tiles = [
        np.hstack(
            [
                np.asarray(Image.open(o / "people" / s / f"overlay{i}.png"))
                for i in (1, 2)
            ]
        )
        for s in ids
    ]
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    Image.fromarray(
        np.vstack([np.hstack(tiles[k : k + 2]) for k in range(0, len(tiles), 2)])
    ).save(o / "overlays.jpg", quality=91)
    (o / "eligible.json").write_text(json.dumps(ids))
    print("Complete", len(ids))


if __name__ == "__main__":
    main()
