"""Gap-aware feasible GLS and complete-run deletion replays. No response imputation."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy.ndimage import binary_erosion
from scipy.optimize import minimize_scalar
from scipy.linalg import cho_factor, cho_solve
from PIL import Image
from feedback import check
from prepare import js
from manuscript_stats import tsv
from pilot import MOTION, responses
from guess_film import patterns
from gap_stage import paths, cohort, validate_ix
from stage_card import panel


def whiten(a, rho, ix):
    # A latent stationary AR(1) has transition rho**k over k omitted time steps.
    check(
        len(ix) == len(a) and np.all(np.diff(ix) > 0) and abs(rho) < 1,
        "Invalid observation sequence",
    )
    c = rho ** np.diff(ix)[:, None]
    return np.vstack([a[:1], (a[1:] - c * a[:-1]) / np.sqrt(1 - c * c)])


def motion_design(m, ix):
    lag = np.diff(ix, prepend=ix[0] - 1)
    delta = np.diff(m, axis=0, prepend=m[:1]) / lag[:, None]
    fd = np.abs(delta) @ np.array([1, 1, 1, 50, 50, 50])
    return np.column_stack([m, delta, m * m, delta * delta, fd]), fd


def standardize(x):
    sd = x.std(0)
    check(np.all(sd > 1e-12), "Constant regressor")
    return (x - x.mean(0)) / sd


def nuisance(ix, m, tissue):
    motion, fd = motion_design(m, ix)
    drift = np.cos(np.pi * (ix[:, None] + 0.5) * np.arange(1, 9) / 272)
    resid = tissue - tissue.mean(0)
    d = np.column_stack([drift, np.ones(len(ix))])
    resid -= d @ (np.linalg.pinv(d) @ resid)
    z = standardize(resid[:, resid.std(0) > 1e-6])
    pc = np.linalg.eigh(z @ z.T)[1][:, -6:]
    return np.column_stack([drift, motion, pc, np.eye(len(ix))[:, fd > 0.5]]), fd


def events_at(d, ix, tr, ref):
    t = ix * tr + ref
    ev = d[d.outcome.notna()]
    miss = d[d.outcome.isna()]
    return np.column_stack(
        [
            responses(t, ev.onset, ev.duration),
            *[
                responses(t, v.choice_onset, v.choice_duration).sum(1)
                for v in [ev, miss]
                if len(v)
            ],
        ]
    )


def reml_rho(x, y, ix):
    """Profile a common AR(1) scale on orthonormal residual contrasts."""
    k = np.linalg.qr(x, mode="complete")[0][:, x.shape[1] :]
    z = k.T @ y
    gram = z @ z.T / y.shape[1]
    distance = np.abs(ix[:, None] - ix[None, :])

    def objective(rho):
        cov = k.T @ (rho**distance) @ k
        chol = cho_factor(cov, lower=True)
        scale = np.trace(cho_solve(chol, gram)) / len(z)
        return 2 * np.log(np.diag(chol[0])).sum() + len(z) * np.log(scale)

    fit = minimize_scalar(objective, bounds=(-0.85, 0.85), method="bounded")
    check(fit.success and np.isfinite(fit.fun), "Unidentified AR estimate")
    return fit.x


def gls(y, design, ix, n, restricted=False):
    x = np.column_stack(
        [
            design[:, :n] - design[:, :n].mean(0),
            standardize(design[:, n:]),
            np.ones(len(ix)),
        ]
    )
    check(
        np.linalg.matrix_rank(x) == x.shape[1] and len(ix) > x.shape[1] + 20,
        "Rank or residual df",
    )
    if restricted:
        rho = reml_rho(x, y, ix)
    else:
        e = y - x @ (np.linalg.pinv(x) @ y)
        keep = np.diff(ix) == 1
        rho = np.clip(
            (e[1:][keep] * e[:-1][keep]).sum() / (e[:-1][keep] ** 2).sum(), -0.85, 0.85
        )
    a = whiten(x, rho, ix)
    op = np.linalg.pinv(a)[:n]
    maps = op @ whiten(y, rho, ix)
    check(np.isfinite(maps).all(), "Invalid estimate")
    return maps, dict(
        rho=rho,
        dof=len(ix) - x.shape[1],
        condition=np.linalg.cond(a),
        median_var=np.median((op * op).sum(1)),
    )


def tissue_mask(job, sub, img):
    anat = job / "anatomy" / sub / "anat"
    masks = []
    for key in ["WM", "CSF"]:
        p = nib.load(anat / f"{sub}_label-{key}_probseg.nii.gz")
        arr = resample_from_to(p, (img.shape[:3], img.affine), order=1).get_fdata()
        masks.append(binary_erosion(arr > 0.95))
    return masks[0] | masks[1]


def run(job):
    s, i, replay, restricted = job
    o, prev, g, rec, w = paths()
    root = o if replay else (rec if s == os.environ["SUB"] else g)
    work = root / "jobs" / s
    folder = work / "derivatives" / s / "func"
    grid = np.load(w / "cache" / s / "regions.npz")
    stem = f"{s}_task-card_run-{i:02}"
    prefix = stem + "_space-T1w_desc-"
    obj = nib.load(folder / (prefix + "preproc_bold.nii.gz"))
    mask = nib.load(folder / (prefix + "brain_mask.nii.gz"))
    meta = js(folder / (prefix + "preproc_bold.json"))
    check(bool(meta.get("SliceTimingCorrected", False)) != replay, "Check slice timing")
    ref = Path(
        next(
            k
            for k in js(w / "cache" / s / "sources.json")
            if k.endswith("affective_1.feat/design.mat") and "film24" in k
        )
    )
    main = nib.load(ref.parent / "mask.nii.gz")
    np.testing.assert_allclose(main.affine, obj.affine, atol=1e-4)
    check(main.shape == mask.shape == obj.shape[:3], "Grid mismatch")
    ij = np.rint(grid["xyz"] / main.header.get_zooms()[:3]).astype(int)
    pos = tuple(ij.T)
    x = obj.get_fdata(dtype=np.float32)
    mean = x.mean(-1)
    valid = (mask.get_fdata() > 0) & (mean > 0)
    tissue = valid & tissue_mask(work, s, obj)
    tissue[pos] = False
    check(tissue.sum() > 100, "Missing tissue")
    wm = x[tissue].T.astype(float)
    ok = valid[pos]
    y = x[pos].T.astype(float)
    del x
    y[:, ~ok] = 1.0
    mot = tsv(folder / (stem + "_desc-confounds_timeseries.tsv"))[MOTION].to_numpy(
        float
    )
    labels = tsv(
        work / f"labels{i}.tsv" if replay else root / "labels" / f"{s}_{i}.tsv"
    )
    n = int(labels.outcome.count())
    base = o / ("restricted" if restricted else "estimates") / s
    base.mkdir(exist_ok=True)
    if replay:
        idx = np.array(js(work / "spatial-only.json")["indices"][i - 1])
        validate_ix(idx)
        variants = {"replay": idx}
        t1 = nib.load(work / "anatomy" / s / "anat" / (s + "_desc-preproc_T1w.nii.gz"))
        anat = resample_from_to(t1, main, order=1).get_fdata()
        Image.fromarray(panel(anat, mean, ij, grid)).save(base / f"overlay{i}.png")
    else:
        variants = {"full": np.arange(272)}
        for k in (1, 2):
            variants[f"gap{k}"] = tsv(o / "raw" / str(k) / "frames.tsv").frame.to_numpy(
                int
            )
        feat = root / "film24" / s / f"card_{i}.feat"
        rows = tsv(feat / "trials.tsv")
        np.testing.assert_array_equal(
            rows.trial, labels.dropna(subset=["outcome"]).trial
        )
        ok &= nib.load(feat / "stats/sigmasquareds.nii.gz").get_fdata()[pos] > 0
        betas = np.zeros((n, len(ok)))
        if s == os.environ["SUB"]:
            betas[:, ok] = patterns(feat, tuple(ij[ok].T), main, rows.pe)
        else:
            ar = np.load(prev / "people" / s / f"card_{i}.npz")
            ok &= ar["shared"]
            betas[:, ar["shared"]] = ar["maps"]
        np.savez(base / f"film{i}.npz", ok=ok, maps=betas)
    clocks = tsv(o / "clocks.tsv")
    step = clocks[
        (clocks.subject == s) & (clocks.task == "card") & (clocks.scan == 4 + i)
    ].dt.item()
    out = []
    for name, ix in variants.items():
        sel = np.arange(len(ix)) if replay else ix
        check(len(y) == len(mot) == (len(ix) if replay else 272), "Time index mismatch")
        conf, fd = nuisance(ix, mot[sel], wm[sel])
        signal = y[sel]
        signal = 100 * (signal - signal.mean(0)) / signal.mean(0)
        offset = 0.97 if replay else meta["StartTime"]
        for clock, tr in [("nominal", 2.0), ("stamp", step)]:
            design = np.column_stack([events_at(labels, ix, tr, offset), conf])
            maps, diag = gls(signal, design, ix, n, restricted)
            out.append(
                dict(
                    subject=s,
                    run=i,
                    mode=name,
                    clock=clock,
                    mean_fd=fd.mean(),
                    bad=sum(fd > 0.5),
                    observed=len(ix),
                    tissue=tissue.sum(),
                    **diag,
                )
            )
            np.savez(base / f"{name}_{clock}{i}.npz", ok=ok, maps=maps.astype("f4"))
    print("Run checked", i, replay, len(y), flush=True)
    return out


def main():
    o, prev, *_ = paths()
    check(sys.argv[1] in ("controls", "spatial"), "Analysis selection")
    restricted = "--reml" in sys.argv[2:]
    (o / ("restricted" if restricted else "estimates")).mkdir(exist_ok=True)
    replay = sys.argv[1] == "spatial"
    if replay:
        jobs = [(s, i, True) for s in cohort() for i in [1, 2]]
    else:
        jobs = [(s, i, False) for s in js(prev / "eligible.json") for i in [1, 2]] + [
            (os.environ["SUB"], 1, False)
        ]
    with ProcessPoolExecutor(5) as pool:
        d = pd.DataFrame(sum(pool.map(run, [(*j, restricted) for j in jobs]), []))
    prefix = "reml_" if restricted else ""
    d.to_csv(o / (prefix + sys.argv[1] + "_design.tsv"), index=False, sep="\t")
    print("Complete", len(jobs))


if __name__ == "__main__":
    main()
