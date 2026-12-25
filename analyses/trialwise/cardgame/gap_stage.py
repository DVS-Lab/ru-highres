"""Stage observed volumes for spatial transforms only, with immutable time indices."""

import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
import nibabel as nib
import pydicom
import pandas as pd
from scipy.io import loadmat
from feedback import check
from audit_missing import scan_clock
from source_audit import files
from prepare import js, digest
from stage import write_json
from recover_single import build_events
from guess_film import events


def paths():
    return tuple(Path(os.environ[k]) for k in ["O", "PREV", "G", "REC", "W"])


def cohort():
    o, prev, *_ = paths()
    people = js(prev / "eligible.json")
    return ["sub-" + os.environ["MISSING_LABEL"], people[0], people[len(people) // 2]]


def validate_ix(ix):
    check(
        ix[0] == 0 and ix[-1] == 271 and np.all(np.diff(ix) > 0),
        "Broken original indices",
    )
    check(len(ix) > 200 and len(ix) < 272, "Unexpected series length")


def assemble(folder, target):
    from nibabel.nicom.dicomreaders import mosaic_to_nii

    paths = files(folder)
    probe = target / "probe"
    probe.mkdir()
    shutil.copyfile(paths[0], probe / "image.dcm")
    subprocess.run(
        ["dcm2niix", "-b", "y", "-ba", "y", "-z", "n", "-f", "ref", str(probe)],
        check=True,
    )
    ref = nib.load(probe / "ref.nii")
    meta = js(probe / "ref.json")
    data = np.empty((128, 128, 30, len(paths)), dtype=np.int16)
    orient = np.array([[0, -1, 0, 127], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    uids = set()
    instances = set()
    rows = []
    for j, p in enumerate(paths):
        ds = pydicom.dcmread(p)
        uids.add((ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.SeriesNumber))
        instances.add(ds.SOPInstanceUID)
        k = int(ds.InstanceNumber) - 1
        rows.append((k, scan_clock(ds) + 2 * (k + 1), digest(p)))
        image = mosaic_to_nii(ds)
        np.testing.assert_allclose(image.affine @ orient, ref.affine, atol=1e-4)
        vol = image.get_fdata().swapaxes(0, 1)[:, ::-1]
        data[..., j] = vol
        np.testing.assert_array_equal(vol, data[..., j])
    ix = np.array([v[0] for v in rows])
    validate_ix(ix)
    check(len(uids) == 1 and len(instances) == len(ix), "Non-unique DICOMs")
    np.testing.assert_array_equal(ref.get_fdata().squeeze(), data[..., 0])
    t = np.array([v[1] for v in rows])
    dt = np.diff(t) / np.diff(ix)
    check(np.all(abs(dt - 2) < 0.02), "DICOM frame gap mismatch")
    pd.DataFrame(dict(frame=ix, time=t - t[0], sha256=[v[2] for v in rows])).to_csv(
        target / "frames.tsv", sep="\t", index=False
    )
    return data, ref, meta, ix


def stage(label):
    o, prev, g, rec, w = paths()
    sub = cohort()[label]
    job = o / "jobs" / sub
    inputs = job / "pilot/input"
    func = inputs / sub / "func"
    func.mkdir(parents=True)
    (job / "logs").mkdir()
    base = Path(os.environ["GAPMAIN"]) if label == 0 else g / "jobs" / sub
    source = base / "pilot/input"
    check((source / sub).is_dir(), "Mismatched participant")
    for name in ["anat", "fmap"]:
        shutil.copytree(source / sub / name, inputs / sub / name)
    for name in ["dataset_description.json", "README"]:
        shutil.copyfile(source / name, inputs / name)
    shutil.copytree(base / "pilot/estimate", job / "pilot/estimate")
    shutil.copyfile(base / "pilot/estimate.json", job / "pilot/estimate.json")
    anat = base / ("derivatives" if label == 0 else "anatomy")
    shutil.copytree(anat / sub / "anat", job / "anatomy" / sub / "anat")
    shutil.copyfile(
        anat / "dataset_description.json", job / "anatomy/dataset_description.json"
    )
    targets = []
    indices = []
    for i in (1, 2):
        stem = f"{sub}_task-card_run-{i:02}_bold"
        dest = func / (stem + ".nii.gz")
        if label == 0:
            root = Path(os.environ["T2"]) / (os.environ["RU_DICOM_PREFIX"] + sub[4:])
            (folder,) = root.glob(f"*/*CARD*_{10 + i}")
            raw = o / "raw" / str(i)
            raw.mkdir()
            data, ref, meta, ix = assemble(folder, raw)
            check(meta["SeriesNumber"] == 10 + i, "Wrong imaging series")
            prior = js(next((source / sub / "func").glob("*bold.json")))
            for key in [
                "RepetitionTime",
                "EchoTime",
                "PhaseEncodingDirection",
                "TotalReadoutTime",
                "FlipAngle",
            ]:
                check(meta[key] == prior[key], "Wrong acquisition protocol")
            z = js(rec / "jobs" / os.environ["SUB"] / "timing.json")
            check(z["kept"] == 272, "Reference schedule")
            log = Path(os.environ["BEHAV"]) / sub[4:] / f"{sub[4:]}_GuessingGame{i}.mat"
            d = loadmat(log, simplify_cells=True)
            check(542 < d["run_time"] < 545, "Run interrupted")
            tr = pd.DataFrame(d["data"])
            ev = build_events(tr)
            events(tr, ev, i).to_csv(job / f"labels{i}.tsv", sep="\t", index=False)
            meta = {k: meta[k] for k in prior if k in meta}
            meta.update(TaskName="card", B0FieldSource="greLong")
        else:
            ix = pd.read_csv(o / "raw" / str(i) / "frames.tsv", sep="\t").frame.values
            validate_ix(ix)
            ref = nib.load(source / sub / "func" / dest.name)
            data = np.asarray(ref.dataobj)[..., ix]
            meta = js(source / sub / "func" / (stem + ".json"))
            shutil.copyfile(g / "labels" / f"{sub}_{i}.tsv", job / f"labels{i}.tsv")
        out = nib.Nifti1Image(data, ref.affine)
        out.header.set_zooms((*ref.header.get_zooms()[:3], 2.0))
        out.header.set_xyzt_units("mm", "sec")
        nib.save(out, dest)
        np.testing.assert_array_equal(np.asarray(nib.load(dest).dataobj), data)
        meta.pop("SliceTiming", None)
        write_json(func / (stem + ".json"), meta)
        targets.append("bids::" + dest.relative_to(inputs).as_posix())
        indices.append(ix.tolist())
        print("Staged", i, len(ix), flush=True)
    path = inputs / sub / "fmap" / (sub + "_fieldmap.json")
    field = js(path)
    check(field["B0FieldIdentifier"] == "greLong", "Fieldmap")
    write_json(path, dict(field, IntendedFor=targets))
    write_json(job / "spatial-only.json", dict(spatial_only=True, indices=indices))
    subprocess.run(["bash", str(o / "src/run.sh"), str(job), sub[4:]], check=True)


if __name__ == "__main__":
    import sys

    stage(int(sys.argv[1]))
