"""Cache only checked trial maps and anatomical labels in private participant space."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from feedback import TASKS, check
from guess_film import checked_runs, patterns
from manuscript_stats import tsv
from pilot import one, read_bridge
from review_rsa import support
from compare import to_anatomy

ATLAS_HASH = {
    "cort": "7397ffdbae7559e0f0aa6237f998dc0f6aca3f9db9009f6ffa637c0c62b686ca",
    "sub": "72140df8117250d915b753ca2937e078c917525d206e6185e2c1b4ab703fbfcc",
}
# Maximum-probability labels are XML index + 1. Exclude broad cortex/WM and ventricles.
NUCLEI = (4, 5, 6, 7, 8, 9, 10, 11, 15, 16, 17, 18, 19, 20, 21)


def atlas_labels(cortex, sub, right):
    check(cortex.max() <= 48 and sub.max() <= 21, "Unexpected Harvard-Oxford labels")
    labels = np.where(cortex > 0, cortex + 48 * right, 0)
    return np.where(np.isin(sub, NUCLEI), sub + 96, labels).astype("u1")


def anatomical(batch, sub, ref):
    images = {}
    for key, digest in ATLAS_HASH.items():
        folder = Path(os.environ["FSLDIR"]) / "data/atlases/HarvardOxford"
        path = folder / f"HarvardOxford-{key}-maxprob-thr25-2mm.nii.gz"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Atlas version")
        images[key] = nib.load(path)
    a, b = images.values()
    np.testing.assert_allclose(a.affine, b.affine)
    check(
        a.shape == b.shape and nib.aff2axcodes(a.affine) == ("L", "A", "S"),
        "Atlas grid",
    )
    x = np.arange(a.shape[0]) * a.affine[0, 0] + a.affine[0, 3]
    labels = atlas_labels(a.get_fdata(), b.get_fdata(), (x >= 0)[:, None, None])
    source = sitk.GetImageFromArray(labels.T)
    source.CopyInformation(sitk.ReadImage(a.get_filename()))
    bridge = read_bridge(one(batch / "refs", "*xfm.h5"))
    folder = batch / "jobs" / sub / "derivatives" / sub / "anat"
    mni = sitk.ReadTransform(str(one(folder, "*from-MNI152NLin2009cAsym_to-T1w*.h5")))
    projected = to_anatomy(
        source,
        sitk.ReadImage(ref.get_filename()),
        sitk.CompositeTransform([bridge, mni]),
    )
    return projected.T


def participants(root):
    values = json.loads((root / "participants.json").read_text())
    check(len(set(values)) == len(values), "Duplicate participant")
    return set(values)


def extract(job):
    batch, model, guessing, sub, out = job
    folder = out / sub
    folder.mkdir(mode=0o700)
    ref, masks, _ = support(batch, sub, batch / "jobs" / sub)
    runs, main = checked_runs(guessing, None, sub, batch, model, ref, TASKS)
    both = np.zeros_like(main)
    if guessing:
        src = json.loads((guessing / "sources.json").read_text())[sub]
        check(
            Path(src["model"]).samefile(model) and Path(src["batch"]).samefile(batch),
            "Unmatched main inputs",
        )
        games, card = checked_runs(
            guessing, guessing / "film24", sub, batch, model, ref, ["card"]
        )
        both = main & card
        runs.update(games)
    regions = {name: masks[name][main] for name in ("ventral", "dorsal")}
    for name, keep in regions.items():
        check(
            keep.sum() == masks[name].sum() and keep.sum() > 10,
            "Striatal mask mismatch",
        )
        if guessing:
            check(
                (keep & both[main]).sum() >= 0.99 * keep.sum(),
                "Review striatal support",
            )
    labels = anatomical(batch, sub, ref)[main]
    np.savez(folder / "grid.npz", **regions, both=both[main], labels=labels)
    versions = set()
    for (task, i), (feat, events, pe) in runs.items():
        versions.add(json.loads((feat / "checked.json").read_text())["fsl"])
        ix = np.where(both if task == "card" else main)
        x = patterns(feat, ix, ref, pe)
        check(len(x) == len(events) and np.isfinite(x).all(), "Invalid trial maps")
        np.save(folder / f"{task}_{i}.npy", x, allow_pickle=False)
        events.to_csv(folder / f"{task}_{i}.tsv", sep="\t", index=False)
    check(len(versions) == 1, "Mixed FILM versions")
    return dict(
        subject=sub,
        main=int(main.sum()),
        paired=int(both.sum()),
        version=versions.pop(),
    )


def stage(original, review, guessing, roster, out, workers):
    extension = review / "extension21"
    motion = tsv(extension / "paired/motion.tsv")
    subjects = participants(roster)
    check(
        subjects == set(motion.loc[motion.lower_motion, "subject"])
        and len(subjects) == 19,
        "Review main roster",
    )
    games = participants(guessing) & subjects
    check(len(games) == 17, "Review guessing pairs")
    out.mkdir(mode=0o700)
    jobs = [
        (batch, root, guessing if s in games else None, s, out)
        for batch, root in [
            (original, review / "film24"),
            (extension, extension / "film24"),
        ]
        for s in sorted(participants(batch) & subjects)
    ]
    check(
        len(jobs) == len(subjects) and {j[3] for j in jobs} == subjects,
        "Batch mismatch",
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        inventory = []
        for item in pool.map(extract, jobs):
            inventory.append(item)
            print("Validated", len(inventory), "of", len(jobs), flush=True)
    check(len({r["version"] for r in inventory}) == 1, "Mixed FILM versions")
    (out / "inventory.json").write_text(json.dumps(inventory, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "review", "guessing", "roster", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--workers", type=int, default=6)
    stage(**vars(cli.parse_args()))
