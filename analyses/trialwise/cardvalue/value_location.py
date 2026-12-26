"""Secondary fixed location, limited to registered voxels in the original ROI cache."""

import numpy as np
import nibabel as nib
import SimpleITK as sitk
from pathlib import Path
from pilot import one, read_bridge
from prepare import js
from study import KEYS, A, put
from manuscript_stats import tsv
from cohorts import groups
from value_data import W, G, CARD, estimate
from localizer import design
from glm_card import fit
from regional_slopes import controls, slopes


def main():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    sources = js(G / "sources.json")
    d = tsv(CARD / "trials.tsv")
    rows = []
    for s in groups()["paired"]:
        source = sources[s]
        batch = Path(source["batch"])
        f = W / "cache" / s
        anatomy = batch / "jobs" / s / "derivatives" / s / "anat"
        native = sitk.ReadTransform(
            str(one(anatomy, "*from-MNI152NLin2009cAsym_to-T1w*.h5"))
        )
        bridge = read_bridge(one(batch / "refs", "*xfm.h5"))
        warp = sitk.CompositeTransform([bridge, native])
        ref = nib.load(Path(source["model"]) / s / "affective_1.feat/mask.nii.gz")
        grid = np.load(f / "regions.npz")
        coords = grid["xyz"] / ref.header.get_zooms()[:3]
        lps = nib.affines.apply_affine(ref.affine, coords) * [-1, -1, 1]
        mni = np.array([warp.TransformPoint(tuple(v)) for v in lps]) * [-1, -1, 1]
        inside = np.linalg.norm(mni - [9, 14, -7], axis=1) <= 5
        vs = inside & grid["ventral"]
        record = dict(cached=int(inside.sum()), vs=int(vs.sum()))
        if vs.sum() >= 20:
            meta = {r["key"]: r for r in js(f / "done.json")}
            for task, i in KEYS:
                k = f"{task}_{i}"
                frame = d[(d.subject == s) & (d.task == task) & (d.run == i)]
                with np.load(f / (k + "_fit.npz")) as a:
                    fb, nuisance = design(frame, a["x"], meta[k]["start"], frame.deck)
                    y = a["y"][:, vs].mean(1).astype(float)
                z = np.load(f / (k + "_24.npy"))[:, vs].mean(1)
                c = controls(frame, task)
                level = fit(np.column_stack([fb.sum(1), nuisance, fb @ c]), y)[0][0]
                record[task] = record.get(task, 0) + level / 2
                vals = (
                    {"points": frame.points}
                    if task == A
                    else {
                        "expectedness": -frame.surprise_bits,
                        "U": frame.shift_pp,
                        "P": frame.programmed,
                    }
                )
                for label, v in vals.items():
                    b = slopes(fb, nuisance, c, y, z, v)["ar"]
                    record[label] = record.get(label, 0) + b / 2
        rows.append(record)
    import pandas as pd

    a = pd.DataFrame(rows)
    put(
        "fixed_location",
        [
            dict(metric=k, minimum=a[k].min(), maximum=a[k].max(), **estimate(a[k]))
            for k in a
        ],
    )
    print("Approximate VS intersection only", len(a))


if __name__ == "__main__":
    main()
