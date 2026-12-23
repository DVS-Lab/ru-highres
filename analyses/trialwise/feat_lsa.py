"""Whole-brain LS-A via FEAT's statistics stage on fMRIPrep derivatives."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import nibabel as nib
import numpy as np
import pandas as pd

from estimates import eligibility
from feedback import check


def design(frame, events, out, *, volumes=326):
    names = [f"outcome_{i}" for i in events.trial]
    n = len(names)
    check(n >= 4 and list(frame.columns[:n]) == names, "Wrong trial order")
    check(
        frame.columns[n] == "decisions" and np.all(frame.intercept == 1),
        "Missing decision or intercept",
    )
    # FILM removes the temporal mean. Preserve trial units; rescale only nuisance columns.
    x = frame.drop(columns="intercept").to_numpy(float)
    x -= x.mean(axis=0)
    check(len(x) == volumes and np.isfinite(x).all() and (x.std(axis=0) > 0).all(), "Invalid design")
    x[:, n:] /= x[:, n:].std(axis=0)
    k = x.shape[1]
    check(k < len(x) - 1 and np.linalg.matrix_rank(x) == k, "Rank-deficient design")
    pd.DataFrame(x, columns=frame.drop(columns="intercept").columns).to_csv(
        out / "columns.tsv", sep="\t", index=False
    )
    events.assign(pe=np.arange(1, n + 1)).to_csv(out / "trials.tsv", sep="\t", index=False)
    with (out / "design.mat").open("w") as f:
        f.write(f"/NumWaves\t{k}\n/NumPoints\t{len(x)}\n/PPheights\t")
        f.write(" ".join(map(str, np.ptp(x, axis=0))) + "\n\n/Matrix\n")
        np.savetxt(f, x, fmt="%.15g")
    with (out / "design.con").open("w") as f:
        for i, name in enumerate(names, 1):
            f.write(f"/ContrastName{i}\t{name}\n")
        ones = " ".join(["1"] * n)
        f.write(
            f"/NumWaves\t{k}\n/NumContrasts\t{n}\n/PPheights\t{ones}\n/RequiredEffect\t{ones}\n\n/Matrix\n"
        )
        np.savetxt(f, np.eye(n, k), fmt="%d")
    # This is a stats-stage control file, not a request to regenerate the VEST design.
    opts = dict(
        version="6.00",
        inmelodic=0,
        level=1,
        analysis=2,
        inputtype=1,
        outputdir="{" + str(out) + "}",
        tr=2,
        npts=len(x),
        ndelete=0,
        filtering_yn=0,
        temphp_yn=0,
        templp_yn=0,
        smooth=0,
        mc=0,
        bet_yn=0,
        st=0,
        stats_yn=1,
        prewhiten_yn=1,
        perfsub_yn=0,
        motionevs=0,
        motionevsbeta='""',
        confoundevs=0,
        evs_orig=k,
        evs_real=k,
        ncon_real=n,
        ncon_orig=n,
        poststats_yn=0,
        thresh=0,
    )
    for i in range(1, k + 1):
        opts[f"shape{i}"] = 0
        opts[f"deriv_yn{i}"] = 0
    (out / "design.fsf").write_text(
        "".join(f"set fmri({key}) {value}\n" for key, value in opts.items())
    )
    return x


def image(path, ref):
    obj = nib.load(path)
    check(
        obj.shape == ref.shape and np.allclose(obj.affine, ref.affine, atol=1e-4), "Wrong map grid"
    )
    return obj.get_fdata(dtype=np.float32)


def fit(batch, sub, task, run):
    start = time.monotonic()
    job = batch / "jobs" / sub
    fl = batch / "first-level"
    audit = fl / "reliability" / sub
    src = fl / "results" / sub
    check(eligibility(job) == "ready" and (audit / "audit.json").is_file(), "Not audited")
    key = f"{task}_{run}"
    out = batch / "feat-lsa" / sub / (key + ".feat")
    out.mkdir(parents=True, mode=0o700)
    (out / "logs").mkdir()
    frame = pd.read_csv(audit / f"{key}_lsa.tsv", sep="\t")
    table = pd.read_csv(src / f"{task}_events.tsv", sep="\t")
    events = table.loc[
        table.run == run, ["beta_row", "scan", "run", "trial", "onset", "legacy_level"]
    ]
    x = design(frame, events, out)
    func = job / "derivatives" / sub / "func"
    stem = f"{sub}_task-{task}_run-{run:02}_space-T1w_desc-"
    ref = nib.load(func / (stem + "brain_mask.nii.gz"))
    obj = nib.load(func / (stem + "preproc_bold.nii.gz"))
    grid = np.load(src / "grid.npz")
    idx = tuple(grid["indices"].T)
    check(
        obj.shape == (*ref.shape, len(x))
        and np.allclose(obj.affine, ref.affine)
        and np.allclose(ref.affine, grid["affine"])
        and np.isclose(obj.header.get_zooms()[3], 2),
        "Grid mismatch",
    )
    mask = ref.get_fdata() > 0
    check(mask[idx].all() and mask.sum() > len(idx[0]) * 5, "Not a whole-brain mask")
    y = obj.get_fdata(dtype=np.float32, caching="unchanged")
    y[~mask] = 0
    mean = y.mean(axis=3, dtype=np.float64)
    check(np.isfinite(y).all(), "Nonfinite in-mask signal")
    excluded = mask & (mean <= 0)
    check(not excluded[idx].any() and excluded.sum() < mask.sum() * 0.01, "Review signal loss")
    nib.save(nib.Nifti1Image(excluded.astype(np.uint8), ref.affine), out / "nonpositive.nii.gz")
    mask &= ~excluded
    y[excluded] = 0
    mean[excluded] = 0
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), ref.affine), out / "mask.nii.gz")
    nib.save(nib.Nifti1Image(mean.astype(np.float32), ref.affine), out / "mean_func.nii.gz")
    # Verify the input, trial order and demeaning against the published Python estimates.
    roi = y[idx].T.astype(float)
    roi = 100 * (roi / roi.mean(axis=0) - 1)
    ols = np.linalg.lstsq(x, roi, rcond=1e-10)[0][: len(events)]
    np.testing.assert_allclose(ols, np.load(audit / f"{key}_lsa_betas.npy"), rtol=1e-6, atol=1e-6)
    nib.save(nib.Nifti1Image(y, obj.affine, obj.header), out / "filtered_func_data.nii.gz")
    del y
    fit_stats(out, sub, task, run, events, x, ref, idx, mask, mean, excluded, start)


def fit_stats(out, sub, task, run, events, x, ref, idx, mask, mean, excluded, start, **metadata):
    """Run the stats stage on prepared inputs and publish only checked fits."""
    key = f"{task}_{run}"
    (out / "absbrainthresh.txt").write_text("0\n")
    fs = Path(os.environ["FSLDIR"])
    cmd = [str(fs / "bin/feat"), "design.fsf", "-D", str(out), "-I", "1", "-stats"]
    print(time.ctime(), sub, key, mask.sum(), x.shape, "FEAT", flush=True)
    subprocess.run(cmd, cwd=out, check=True)
    log = (out / "logs/feat3_stats").read_text()
    check(
        "film_gls" in log and "--sa" in log and "--noest" not in log and "--con=design.con" in log,
        "Check FILM options",
    )
    stats = out / "stats"
    dof = float((stats / "dof").read_text().strip())
    check(0 < dof <= len(x), "Invalid degrees of freedom")
    sigma = image(stats / "sigmasquareds.nii.gz", ref)
    valid = np.isfinite(sigma) & (sigma > 0)
    check(
        valid[idx].all() and (valid & mask).sum() >= 0.99 * mask.sum() and not valid[~mask].any(),
        "Check fitted coverage",
    )
    betas = []
    for i in range(1, len(events) + 1):
        pe = image(stats / f"pe{i}.nii.gz", ref)
        var = image(stats / f"varcope{i}.nii.gz", ref)
        check(
            np.isfinite(pe[valid]).all()
            and np.isfinite(var[valid]).all()
            and (var[valid] > 0).all(),
            "Invalid trial map",
        )
        np.testing.assert_allclose(
            pe[idx], image(stats / f"cope{i}.nii.gz", ref)[idx], rtol=1e-4, atol=1e-5
        )
        betas.append(100 * pe[idx].astype(float) / mean[idx])
    np.save(out / "roi_psc.npy", np.stack(betas), allow_pickle=False)
    report = dict(
        fsl=(fs / "etc/fslversion").read_text().strip(),
        subject=sub,
        task=task,
        run=run,
        scan=int(events.scan.iloc[0]),
        trials=len(events),
        mask=int(mask.sum()),
        nonpositive=int(excluded.sum()),
        fitted=int(valid.sum()),
        voxels_roi=len(idx[0]),
        dof=dof,
        seconds=round(time.monotonic() - start, 2),
        **metadata,
    )
    tmp = out / "checked.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(out / "checked.json")
    print(time.ctime(), report, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", type=Path)
    p.add_argument("sub")
    p.add_argument("task", choices=["affective", "informative"])
    p.add_argument("run", type=int, choices=[1, 2])
    fit(**vars(p.parse_args()))
