"""Quantify archived ROI coverage and trace fMRIPrep 26 BET/AFNI exclusions."""

import argparse
import gzip
import hashlib
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_erosion, binary_fill_holes

from compare import ATLAS_HASH, one, to_anatomy, voxels
from stage import check, write_json

SOURCES = {
    "anterior": "a_hpc",
    "posterior": "p_hpc",
    "dorsal": "executive_7sub",
    "ventral": "limbic_7sub",
}
BRIDGE_HASH = "2e3869a07b96aec406e0419ca2e434afc54882d37cc212b933b139d1b63a4dfe"


def read_bridge(path):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == BRIDGE_HASH, "Wrong bridge")
    return sitk.ReadTransform(str(path))


def map_rois(rois, reference, transforms, bridge):
    # ITK applies the last transform first: run -> T1w -> 2009c -> FSL.
    # The Harvard-Oxford comparator is already on the 2009c template.
    hospa = sitk.CompositeTransform(transforms)
    fsl = sitk.CompositeTransform([bridge, *transforms])
    return {
        name: to_anatomy(image, reference, hospa if name == "accumbens" else fsl).T > 0
        for name, image in rois.items()
    }


def load_rois(folder, atlas):
    result = {}
    for name, stem in SOURCES.items():
        path = folder / (stem + ".nii.gz")
        src = nib.load(path)
        check(
            src.shape == (91, 109, 91)
            and np.allclose(
                src.affine, [[-2, 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]]
            ),
            "Expected FSL 2 mm grid",
        )
        check(np.array_equal(np.unique(src.get_fdata()), [0, 1]), "Expected binary source mask")
        result[name] = sitk.ReadImage(str(path))
    check(hashlib.sha256(atlas.read_bytes()).hexdigest() == ATLAS_HASH, "Wrong HOSPA atlas")
    hospa = sitk.ReadImage(str(atlas))
    result["accumbens"] = (hospa == 11) | (hospa == 21)
    return result


def signals(path, selection):
    # One sequential pass; only keep voxels used in this diagnostic.
    img = nib.load(path)
    check(img.shape[:3] == selection.shape and img.shape[3] == 326, "Unexpected time series")
    pr = img.dataobj
    size = selection.size * pr.dtype.itemsize
    values = []
    with gzip.open(path, "rb") as stream:
        stream.seek(pr.offset)
        for _ in range(img.shape[3]):
            vol = np.frombuffer(stream.read(size), dtype=pr.dtype).reshape(
                selection.shape, order="F"
            )
            values.append(vol[selection] * pr.slope + pr.inter)
    series = np.array(values, dtype=np.float64)
    check(np.isfinite(series).all(), "Invalid time series")
    sd = series.std(axis=0, ddof=1)
    tsnr = np.divide(series.mean(axis=0), sd, out=np.zeros_like(sd), where=sd > 0)
    return tsnr


def breakdown(roi, first, second):
    return dict(
        total=int(roi.sum()),
        bet_lost=int((roi & ~first).sum()),
        afni_additional=int((roi & first & ~second).sum()),
        final=int((roi & first & second).sum()),
    )


def probe(path, first, final, rois, brain, ref):
    stats = {}
    combined = {}
    for mode in ("replay", "before", "lower", "padded"):
        if mode == "padded":
            # fslmerge uses the first end-slice origin. Verify the index
            # correspondence directly; never use the padded image's affine.
            extended = nib.load(path / "extended.nii.gz")
            central = np.s_[:, :, 13:43]
            check(
                np.array_equal(extended.dataobj[central], ref.get_fdata()),
                "Padded central slices do not match the reference",
            )
            candidate = voxels(path / "strip_mask.nii.gz", extended)[central] > 0
        else:
            candidate = voxels(path / (mode + "_mask.nii.gz"), ref) > 0
        if mode == "replay" and first is not None:
            check(np.array_equal(first, candidate), "BET baseline differs")
        stats[mode] = dict(
            total=int(candidate.sum()),
            outside_anat=int((candidate & ~brain).sum()),
            excluded={k: int((r & ~candidate).sum()) for k, r in rois.items()},
        )
        if mode == "before":
            continue
        combined[mode] = candidate & (voxels(path / (mode + "_afni.nii.gz"), ref) > 0)
        mask = combined[mode]
        if mode == "replay":
            check(np.array_equal(mask, final), "Two-step replay differs from saved mask")
        stats[mode]["combined"] = dict(
            total=int(mask.sum()),
            outside_anat=int((mask & ~brain).sum()),
            added=int((mask & ~final).sum()),
            removed=int((final & ~mask).sum()),
            excluded={k: int((r & ~mask).sum()) for k, r in rois.items()},
        )
    return stats, combined


def audit(args):
    p = args.participant
    mni = sitk.ReadTransform(str(one(p / "anat", "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    bridge = read_bridge(args.bridge)
    t1 = sitk.ReadImage(str(p / "anat" / (p.name + "_desc-brain_mask.nii.gz")))
    rois = load_rois(args.masks, args.atlas)
    full = map_rois(rois, t1, [mni], bridge)
    check(all(v.any() for v in full.values()), "ROI missing on anatomical grid")
    wf = one(args.work, "fmriprep_26_0_wf/" + p.name.replace("-", "_") + "_wf")
    masks = []
    candidates = {}
    results = {}
    for f in sorted((p / "func").glob("*_space-run_boldref.nii.gz")):
        stem = f.name.removesuffix("_space-run_boldref.nii.gz")
        key = stem.removeprefix(p.name + "_")
        ref = nib.load(f)
        target = sitk.ReadImage(str(f))
        transform = sitk.ReadTransform(str(one(p / "func", stem + "_from-run_to-T1w*.txt")))
        native = map_rois(rois, target, [mni, transform.GetInverse()], bridge)
        brain = to_anatomy(t1, target, transform.GetInverse()).T > 0
        sk = wf / ("bold_fit_" + key.replace("-", "_") + "_wf") / "skullstrip_bold_wf"
        first, second = [
            voxels(one(sk / ("skullstrip_" + name + "_pass"), "*brain_mask.nii.gz"), ref) > 0
            for name in ("first", "second")
        ]
        exported = f.parent / (stem + "_space-run_desc-brain_mask.nii.gz")
        final = voxels(exported, ref) > 0
        check(np.array_equal(first & second, final), "Recheck final mask logic")
        slab = sitk.Image(target.GetSize(), sitk.sitkUInt8) + 1
        slab.CopyInformation(target)
        inside = to_anatomy(slab, t1, transform).T > 0
        valid = to_anatomy(sitk.ReadImage(str(exported)), t1, transform).T > 0
        masks.append(valid)
        data = {
            k: dict(
                **breakdown(r, first, second),
                in_slab=float(inside[full[k]].mean()),
                within_mask=float(valid[full[k]].mean()),
            )
            for k, r in native.items()
        }
        run = {"regions": data, "enclosed_holes": int((binary_fill_holes(first) & ~first).sum())}
        if args.probes:
            run["probe"], alternatives = probe(args.probes / key, first, final, native, brain, ref)
            for mode, test in alternatives.items():
                tmp = sitk.GetImageFromArray(test.T.astype(np.uint8))
                tmp.CopyInformation(target)
                in_t1 = to_anatomy(tmp, t1, transform).T > 0
                candidates.setdefault(mode, []).append(in_t1)
        if args.signal:
            selection = np.logical_or.reduce(list(native.values()))
            series_path = f.parent / (stem + "_desc-preproc_bold.nii.gz")
            check(
                np.allclose(nib.load(series_path).affine, ref.affine, atol=1e-4),
                "Native series does not share the run reference grid",
            )
            tsnr = signals(series_path, selection)
            interior = binary_erosion(brain)
            for k, r in native.items():
                for label, subset in (("in", r & final), ("out", r & ~final)):
                    if subset.any():
                        values = tsnr[subset[selection]]
                        data[k][label] = {
                            "median_tsnr": float(np.median(values)),
                            "nonpositive": int((values <= 0).sum()),
                            "in_t1": int(brain[subset].sum()),
                            "in_t1_eroded": int(interior[subset].sum()),
                        }
        results[key] = run
    check(len(masks) == 4, "Expected four reward runs only")
    common = np.logical_and.reduce(masks)
    test_common = {}
    for mode, stack in candidates.items():
        overlap = np.logical_and.reduce(stack)
        test_common[mode] = {k: float(overlap[r].mean()) for k, r in full.items()}
    return {
        "runs": results,
        "common": {k: float(common[r].mean()) for k, r in full.items()},
        "tested_intersections": test_common,
    }


if __name__ == "__main__":
    os.umask(0o077)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("participant", "work", "masks", "atlas", "bridge", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--signal", action="store_true")
    args = parser.parse_args()
    check(not args.output.exists(), "Choose a new output path")
    result = audit(args)
    write_json(args.output, result)
    print(result["common"])
