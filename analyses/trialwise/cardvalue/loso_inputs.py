"""Extend verified native signal caches to fixed bilateral and reference MNI sites."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import nibabel as nib
import SimpleITK as sitk
import numpy as np
from scipy.spatial import cKDTree
from cohorts import groups
from prepare import js, digest
from study import KEYS, put
from pilot import MOTION, one, read_bridge
from guess_film import patterns
from feedback import check
from manuscript_stats import tsv
from value_data import OUT, W, H, G, CARD

GAP, REC, FS = [Path(os.environ[k]) for k in ("GAP", "REC", "FSLDIR")]
sys.path.extend([str(GAP / "src"), str(REC / "src")])
from gap_estimate import events_at, nuisance, whiten, standardize, tissue_mask  # noqa: E402

BATCH = H / "padded-cohort/roi-release"
DEST = OUT / "aligned"
STEMS = dict(
    ventral="limbic_7sub", dorsal="executive_7sub", anterior="a_hpc", posterior="p_hpc"
)


def atlas(files):
    a = FS / "data/atlases"
    p = a / "HarvardOxford/HarvardOxford-sub-maxprob-thr25-2mm.nii.gz"
    files.add(p)
    base = nib.load(p)

    def load(path):
        files.add(path)
        im = nib.load(path)
        np.testing.assert_allclose(im.affine, base.affine, atol=1e-5)
        check(im.shape == base.shape, "Atlas shape")
        return im.get_fdata()

    ho = base.get_fdata()
    s = np.isin(ho, [5, 6, 11, 16, 17, 21])
    h = np.isin(ho, [9, 19])
    v = load(a / "Juelich/Juelich-maxprob-thr25-2mm.nii.gz")
    masks = dict(
        joint=s | h, striatum=s, hippocampus=h, visual=np.isin(v, [81, 82, 83, 84])
    )
    for name, stem in STEMS.items():
        masks[name] = load(BATCH / "refs" / (stem + ".nii.gz")) > 0
    union = np.logical_or.reduce(list(masks.values()))
    xyz = nib.affines.apply_affine(base.affine, np.argwhere(union))
    return xyz, {k: v[union] for k, v in masks.items()}


def sample(s, reference, xyz, files):
    batch = BATCH
    if not (batch / "jobs" / s / "derivatives" / s / "anat").exists():
        batch = batch / "manuscript/reviewer-analyses/extension21"
    native = one(
        batch / "jobs" / s / "derivatives" / s / "anat",
        "*from-MNI152NLin2009cAsym_to-T1w*.h5",
    )
    bridge = one(batch / "refs", "*xfm.h5")
    files.update([native, bridge])
    tf = sitk.CompositeTransform([read_bridge(bridge), sitk.ReadTransform(str(native))])
    # ITK image pull from FSL to native sends native LPS points to template LPS.
    ref = nib.load(reference)
    field = sitk.TransformToDisplacementFieldFilter()
    field.SetReferenceImage(sitk.ReadImage(str(reference)))
    delta = (
        sitk.GetArrayFromImage(field.Execute(tf)).transpose(2, 1, 0, 3).reshape(-1, 3)
    )
    grid = np.indices(ref.shape).reshape(3, -1).T
    world = nib.affines.apply_affine(ref.affine, grid)
    mapped = world + delta * [-1, -1, 1]
    dist, j = cKDTree(mapped).query(xyz)
    for index in j[::500]:
        other = np.array(tf.TransformPoint(tuple(world[index] * [-1, -1, 1]))) * [
            -1,
            -1,
            1,
        ]
        np.testing.assert_allclose(mapped[index], other, atol=1e-4)
    return grid[j], dist


def img(p, ref, files):
    files.add(p)
    a = nib.load(p)
    np.testing.assert_allclose(a.affine, ref.affine, atol=1e-4)
    check(a.shape[:3] == ref.shape, "Grid")
    return a.get_fdata(dtype=np.float32)


def film(feat, ref, pos, trials, files):
    p = feat / "trials.tsv"
    files.add(p)
    rows = tsv(p)
    np.testing.assert_array_equal(rows.trial, trials.trial)
    valid = np.ones(len(pos), bool)
    for name in ["mask", "mean_func", "stats/sigmasquareds"]:
        valid &= img(feat / (name + ".nii.gz"), ref, files)[tuple(pos.T)] > 0
    x = np.zeros((len(rows), len(pos)), float)
    files.update(feat / "stats" / f"pe{i}.nii.gz" for i in rows.pe)
    x[:, valid] = patterns(feat, tuple(pos[valid].T), ref, rows.pe)
    return x, valid


def gls(s, i, root, labels, ref, pos, old, files):
    replay = root == GAP
    work = root / "jobs" / s
    f = work / "derivatives" / s / "func"
    stem = f"{s}_task-card_run-{i:02}"
    prefix = stem + "_space-T1w_desc-"
    p = f / (prefix + "preproc_bold.nii.gz")
    conf = f / (stem + "_desc-confounds_timeseries.tsv")
    meta = f / (prefix + "preproc_bold.json")
    design = GAP / ("spatial_design.tsv" if replay else "controls_design.tsv")
    files.update([conf, meta, design])
    files.update(
        work / "anatomy" / s / "anat" / f"{s}_label-{k}_probseg.nii.gz"
        for k in ("WM", "CSF")
    )
    data = img(p, ref, files)
    ok = (img(f / (prefix + "brain_mask.nii.gz"), ref, files) > 0) & (data.mean(-1) > 0)
    tissue = ok & tissue_mask(work, s, nib.load(p))
    tissue[tuple(old.T)] = False
    wm = data[tissue].T.astype(float)
    good = ok[tuple(pos.T)]
    sig = data[tuple(pos[good].T)].T.astype(float)
    del data
    ix = np.arange(272)
    if replay:
        path = work / "spatial-only.json"
        files.add(path)
        ix = np.array(js(path)["indices"][i - 1])
    diag = tsv(design)
    mode = "replay" if replay else "full"
    row = diag[
        (diag.subject == s)
        & (diag.run == i)
        & (diag["mode"] == mode)
        & (diag.clock == "nominal")
    ]
    rho = row.rho.item()
    check(
        len(ix) == len(sig) == row.observed.item()
        and tissue.sum() == row.tissue.item(),
        "Design",
    )
    mot = tsv(conf)[MOTION].to_numpy(float)
    z, _ = nuisance(ix, mot, wm)
    n = labels.outcome.count()
    x = np.column_stack(
        [events_at(labels, ix, 2.0, 0.97 if replay else js(meta)["StartTime"]), z]
    )
    x = np.column_stack(
        [x[:, :n] - x[:, :n].mean(0), standardize(x[:, n:]), np.ones(len(ix))]
    )
    check(len(ix) - x.shape[1] == row.dof.item(), "Residual df")
    y = 100 * (sig - sig.mean(0)) / sig.mean(0)
    maps = np.zeros((n, len(pos)))
    maps[:, good] = np.linalg.pinv(whiten(x, rho, ix))[:n] @ whiten(y, rho, ix)
    return maps, good, mode + "_nominal"


def stage(job):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    s, kind = job
    files = set()
    xyz, regions = atlas(files)
    cache = W / "cache" / s
    sources = js(cache / "sources.json")
    model = Path(
        next(
            p
            for p in sources
            if p.endswith("affective_1.feat/design.mat") and "film24" in p
        )
    ).parents[1]
    reference = model / "affective_1.feat/mask.nii.gz"
    ref = nib.load(reference)
    grid = cache / "regions.npz"
    files.update([grid, CARD / "trials.tsv", cache / "sources.json"])
    old = np.rint(np.load(grid)["xyz"] / ref.header.get_zooms()[:3]).astype(int)
    pos, dist = sample(s, reference, xyz, files)
    # Validate exactly sampled native locations against previous run estimates.
    _, a, b = np.intersect1d(
        np.ravel_multi_index(pos.T, ref.shape),
        np.ravel_multi_index(old.T, ref.shape),
        return_indices=True,
    )
    arrays = dict(distance=dist)
    verified = []

    def keep(key, x, ok, prior, valid):
        use = ok[a] & valid[b] & (dist[a] <= 2.5)
        check(use.sum() > 100 and np.isfinite(x).all(), "Cache coverage")
        np.testing.assert_allclose(x[:, a[use]], prior[:, b[use]], rtol=2e-5, atol=2e-5)
        verified.append(int(use.sum()))
        arrays[key] = x.astype("f4")
        arrays[key + "_ok"] = ok & (dist <= 2.5)

    trials = tsv(CARD / "trials.tsv")
    for t, i in KEYS:
        key = f"{t}_{i}"
        rows = trials[(trials.subject == s) & (trials.task == t) & (trials.run == i)]
        feat = model / (key + ".feat")
        check(
            digest(feat / "trials.tsv") == sources[str(feat / "trials.tsv")],
            "Changed trials",
        )
        x, ok = film(feat, ref, pos, rows, files)
        p = cache / (key + "_24.npy")
        files.add(p)
        keep(key, x, ok, np.load(p), np.ones(len(old), bool))
    root = {"paired": G, "solo": REC, "gap": GAP}[kind]
    for i in [1] if root == REC else [1, 2]:
        path = (
            root / "jobs" / s / f"labels{i}.tsv"
            if root == GAP
            else root / "labels" / f"{s}_{i}.tsv"
        )
        files.add(path)
        labels = tsv(path)
        x, ok, k = gls(s, i, root, labels, ref, pos, old, files)
        for mode in [k] if root == GAP else [k, "film"]:
            if mode == "film":
                x, ok = film(
                    root / "film24" / s / f"card_{i}.feat",
                    ref,
                    pos,
                    labels.dropna(subset=["outcome"]),
                    files,
                )
            p = GAP / "estimates" / s / f"{mode}{i}.npz"
            files.add(p)
            with np.load(p) as prev:
                keep(
                    ("film" if mode == "film" else "card") + str(i),
                    x,
                    ok,
                    prev["maps"],
                    prev["ok"],
                )
    check(not (DEST / (s + ".npz")).exists(), "Prior alignment")
    np.savez(DEST / (s + ".npz"), **arrays)
    with (DEST / (s + ".sha256")).open("x") as f:
        for p in sorted(files):
            print(digest(p), p, sep="  ", file=f)
    print(
        "Verified", len(verified), "runs; smallest overlap", min(verified), flush=True
    )
    return min(verified)


def roster():
    ids = groups()["paired"]
    extra = set(groups()["main"]) - set(ids)
    (solo,) = [s for s in extra if (REC / "labels" / (s + "_1.tsv")).exists()]
    (gap,) = extra - {solo}
    return [(s, "paired") for s in ids] + [(solo, "solo"), (gap, "gap")]


def main():
    DEST.mkdir(exist_ok=True)
    xyz, regions = atlas(set())
    jobs = [job for job in roster() if not (DEST / (job[0] + ".sha256")).exists()]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(stage, jobs))
    results = []
    for s, kind in roster():
        with np.load(DEST / (s + ".npz")) as a:
            for prefix in ("main", "card", "film"):
                masks = [
                    a[k]
                    for k in a.files
                    if k.endswith("_ok")
                    and (
                        k.startswith(("affective", "informative"))
                        if prefix == "main"
                        else k.startswith(prefix)
                    )
                ]
                if masks:
                    common = np.logical_and.reduce(masks)
                    for k, v in regions.items():
                        results.append(
                            dict(
                                roi=k,
                                method=prefix,
                                sites=v.sum(),
                                covered=(v & common).sum(),
                                p95=np.percentile(a["distance"][v], 95),
                            )
                        )
    import pandas as pd

    d = pd.DataFrame(results)
    put(
        "aligned_coverage",
        d.groupby(["roi", "method", "sites"], as_index=False).agg(
            n=("covered", "size"),
            minimum=("covered", "min"),
            median=("covered", "median"),
            maximum=("covered", "max"),
            distance95_max=("p95", "max"),
        ),
    )
    np.savez(DEST / "atlas.npz", xyz=xyz, **regions)
    print("Aligned", len(roster()))


if __name__ == "__main__":
    main()
