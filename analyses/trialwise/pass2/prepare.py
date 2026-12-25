"""Read-only audit of four-run inputs. Keep this entire cache private."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import nibabel as nib
import numpy as np
import pandas as pd

from archived_design import vest
from continuous import targets
from feature_inputs import participants
from feedback import TASKS, check, trials
from film_motion import checked
from pilot import nuisance, responses, voxels
from review_nuisance import motion24
from review_rsa import support
from spatial_pooling import ROIS
from visual_control import trial_rows


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def js(f):
    return json.loads(f.read_text())


def stage(job):
    batch, expanded, cache, out, sub = job
    folder = out / sub
    if (folder / "done.json").exists():
        return js(folder / "done.json")
    folder.mkdir(exist_ok=True)
    root = batch / "jobs" / sub
    raw = root / "pilot/input" / sub
    der = root / "derivatives" / sub
    ref, masks, coverage = support(batch, sub, root)
    meta = js(der.parent / "dataset_description.json")["GeneratedBy"][0]["Version"]
    echo = js(root / "pilot/estimate.json")
    field = js(raw / "fmap" / f"{sub}_fieldmap.json")
    qc = js(root / "coverage.json")
    patch = (root / "logs/extraction.sha256").read_text().split()[0]
    valid = np.ones(ref.shape, bool)
    records = []
    files = {}
    events = {}
    for task in TASKS:
        frame = targets(batch, sub, task)
        full = trials(raw, task)
        for i in (1, 2):
            key = f"{task}_{i}"
            ev = frame[frame.run == i]
            ev.to_csv(folder / (key + ".tsv"), sep="\t", index=False)
            events[key] = ev
            orig = full[full.run == i]
            check(
                len(orig) == 40 and np.allclose(ev.duration, 1), "Event specification"
            )
            stem = f"{sub}_task-{task}_run-{i:02}"
            f = raw / "func" / (stem + "_bold.json")
            info = js(f)
            img = nib.load(f.with_suffix(".nii.gz"))
            conf = der / "func" / (stem + "_desc-confounds_timeseries.tsv")
            z, fd, cols = nuisance(conf)
            pre = js(der / "func" / (stem + "_space-T1w_desc-preproc_bold.json"))
            time = pre["StartTime"] + np.arange(326) * 2
            desc = (der / "figures" / (stem + "_desc-summary_bold.html")).read_text()
            reg = re.search(r"Registration: (.*?)</li>", desc)[1]
            q = qc["runs"][stem.split("_", 1)[1]]["regions"]
            row = dict(
                key=key,
                task=task,
                scan=int(ev.scan.iloc[0]),
                n=len(ev),
                fd50=int((fd > 0.5).sum()),
                shape=str(img.shape),
                spacing=str(np.round(img.header.get_zooms()[:3], 5).tolist()),
                TR=info["RepetitionTime"],
                TE=info["EchoTime"],
                flip=info["FlipAngle"],
                scanner=info["ManufacturersModelName"],
                slice_times=len(set(info["SliceTiming"])),
                grappa=str(info.get("ParallelReductionFactorInPlane")),
                coil=str(info.get("ReceiveCoilName")),
                fmb="directly measured B0" in desc,
                registration=reg,
                version=meta,
                patch=patch,
                start=pre["StartTime"],
                field=field["Units"],
                echo=echo["MagnitudeEchoTime"],
                delta=echo["DeltaTEms"],
                cosines=sum(k.startswith("cosine") for k in cols),
                spikes=sum(k.startswith("motion_outlier") for k in cols),
                nonsteady=sum(k.startswith("non_steady") for k in cols),
                **{r: float(coverage[r]) for r in masks},
                **{r + "_tsnr": q[r]["in"]["median_tsnr"] for r in ROIS},
            )
            for terms, base in [(6, batch / "feat-lsa"), (24, expanded)]:
                run = base / sub / (key + ".feat")
                mark = checked(run, (sub, task, i))
                check(
                    mark.get("realignment_terms", 6) == terms
                    and mark["scan"] == row["scan"],
                    "Fit mismatch",
                )
                trial_rows(run / "trials.tsv", ev)
                mat = vest(run / "design.mat")
                names = pd.read_csv(run / "columns.tsv", sep="\t", nrows=0).columns
                feedback = responses(time, ev.onset, ev.duration)
                decisions = [
                    responses(time, a.choice_onset, a.choice_duration).sum(1)
                    for a in (ev, orig[orig.outcome.isna()])
                    if len(a)
                ]
                extra = pd.DataFrame(z, columns=cols)
                if terms == 24:
                    extra = motion24(extra)
                x = np.column_stack([feedback, *decisions, extra])
                x -= x.mean(0)
                x[:, len(ev) :] /= x[:, len(ev) :].std(0)
                np.testing.assert_allclose(mat, x, atol=1e-5, rtol=1e-5)
                check(
                    list(names[-len(extra.columns) :]) == list(extra.columns),
                    "Misaligned confounds",
                )
                log = (run / "logs/feat3_stats").read_text()
                check(
                    "--thr=0" in log and "--sa" in log and "film_gls" in log,
                    "Stats log",
                )
                row[f"df{terms}"] = int(float((run / "stats/dof").read_text()))
                check(row[f"df{terms}"] == mark["dof"], "Degrees of freedom")
                for k in ["mask", "mean_func", "stats/sigmasquareds"]:
                    valid &= voxels(run / (k + ".nii.gz"), ref) > 0
                for a in [
                    run / "design.mat",
                    run / "checked.json",
                    run / "trials.tsv",
                    conf,
                    f,
                ]:
                    files[str(a)] = digest(a)
            check(row["df6"] - row["df24"] == 18, "Unexpected df change")
            records.append(row)
    for roi in ROIS:
        check(not (masks[roi] & ~valid).any(), "ROI lost voxels")
    for roi in masks:
        masks[roi] &= valid
    union = np.logical_or.reduce(list(masks.values()))
    np.savez(
        folder / "regions.npz",
        xyz=np.argwhere(union) * ref.header.get_zooms()[:3],
        **{k: v[union] for k, v in masks.items()},
    )
    use_cache = (cache / sub / "grid.npz").exists()
    if use_cache:
        with np.load(cache / sub / "grid.npz") as grid:
            for roi in ROIS[:2]:
                np.testing.assert_array_equal(masks[roi][valid], grid[roi])
    for key, ev in events.items():
        for terms, base in [(6, batch / "feat-lsa"), (24, expanded)]:
            run = base / sub / (key + ".feat")
            mean = voxels(run / "mean_func.nii.gz", ref)[union].astype(float)
            if terms == 24 and use_cache:
                src = cache / sub / (key + ".npy")
                trial = pd.read_csv(src.with_suffix(".tsv"), sep="\t")
                np.testing.assert_array_equal(
                    trial[["trial", "scan"]], ev[["trial", "scan"]]
                )
                x = np.load(src, mmap_mode="r")[:, union[valid]]
                files[str(src)] = digest(src)
            else:
                x = (
                    np.stack(
                        [
                            voxels(run / "stats" / f"pe{k + 1}.nii.gz", ref)[union]
                            for k in range(len(ev))
                        ]
                    ).astype(float)
                    * 100
                    / mean
                )
            check(np.isfinite(x).all(), "Nonfinite maps")
            np.save(folder / f"{key}_{terms}.npy", x)
        # Centered, unsmoothed signal for a new fixed-design GLS approximation.
        src = run / "filtered_func_data.nii.gz"
        image = nib.load(src)
        np.testing.assert_allclose(image.affine, ref.affine, atol=1e-4)
        y = image.get_fdata(dtype=np.float32)[union].T
        np.savez(
            folder / (key + "_fit.npz"),
            x=vest(run / "design.mat"),
            y=((y - y.mean(0)) * 100 / mean).astype("f4"),
        )
        files[str(src)] = digest(src)
    (folder / "sources.json").write_text(json.dumps(files))
    tmp = folder / "done.tmp"
    tmp.write_text(json.dumps(records))
    tmp.replace(folder / "done.json")
    return records


def main():
    b, v, e, n, f, w = [Path(os.environ[k]) for k in "B V E N F W".split()]
    jobs = [
        (batch, base, f / "inputs", w / "cache", s)
        for batch, base in [(b, v / "film24"), (e, e / "film24")]
        for s in sorted(participants(batch))
    ]
    check(len(jobs) == len(set(j[-1] for j in jobs)) == 21, "Batch overlap")
    pilot = "--pilot" in sys.argv
    with ProcessPoolExecutor(1 if pilot else 8) as pool:
        rows = []
        for j, result in enumerate(pool.map(stage, jobs[:1] if pilot else jobs)):
            rows.extend(dict(subject=jobs[j][-1], **r) for r in result)
            print("checked", j + 1, flush=True)
    if pilot:
        return
    df = pd.DataFrame(rows)
    df.to_csv(w / "audit.tsv", index=False, sep="\t")
    g = df.groupby("subject")
    cov = set(g[list(ROIS)].min().min(1).loc[lambda x: x >= 0.5].index)
    motion = set(g.fd50.max().loc[lambda x: x <= 326 * 0.2].index)
    check(
        cov == participants(n / "results")
        and motion & cov == participants(n / "study19"),
        "Roster review",
    )
    groups = {
        "archive": participants(b),
        "screen19": motion & cov,
        "direct20": cov,
        "all21": set(df.subject),
    }
    (w / "groups.json").write_text(
        json.dumps({k: sorted(v) for k, v in groups.items()})
    )
    print("rosters", len(motion), len(cov), len(motion & cov & participants(b)))


if __name__ == "__main__":
    main()
