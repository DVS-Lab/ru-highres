"""Read-only audit of candidate historical designs, with no assumptions about mask space."""

import argparse
from io import StringIO
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from feedback import check
from regional import OFF, design_noise

MODELS = {
    "points": ("aff", "01", ""),
    "letters_subj": ("inf", "03", "_subj"),
    "letters_other": ("inf", "03", ""),
}


def vest(path):
    header, data = path.read_text().split("/Matrix")
    x = np.loadtxt(StringIO(data), ndmin=2)
    check(x.shape[1] == int(re.search(r"/NumWaves\s+(\d+)", header)[1]), "VEST column mismatch")
    return x


def weights(design, contrasts):
    check(
        len(design) == 326 and np.array_equal(contrasts[:4], np.eye(4, design.shape[1])),
        "Inspect historical feedback contrasts",
    )
    x = design - design.mean(axis=0)
    w = np.linalg.pinv(x, rcond=1e-8)[:4]
    np.testing.assert_allclose(w @ x, np.eye(4, x.shape[1]), atol=1e-6)
    return w


def setting(fsf, key):
    m = re.findall(r"^set " + re.escape(key) + r"\s+(.+)$", fsf, re.M)
    check(len(m) == 1, "Missing or duplicated design setting: " + key)
    return m[0].strip().strip('"')


def audit(project, folder, model, run):
    task, num, suffix = MODELS[model]
    path = folder / f"L1_task-{task}_model-{num}_run-{run:02}{suffix}.feat"
    fsf = (path / "design.fsf").read_text()
    commands = (path / "logs/feat3_stats").read_text(errors="replace").splitlines()
    film = [line for line in commands if "film_gls " in line]
    check(len(film) > 0, "No FILM command")
    files = [setting(fsf, f"fmri(custom{i})") for i in range(1, 5)]
    records = []
    for file in files:
        relative = Path(file.split("/EVfiles/")[-1])
        check(relative.parts[0] == folder.name and ".." not in relative.parts, "Unexpected EV path")
        data = np.loadtxt(project / "EVfiles" / relative, ndmin=2)
        check(data.shape[1] == 3 and np.isfinite(data).all(), "Unexpected EV format")
        records.append(data)
    durations = np.concatenate(records)[:, 1]
    w = weights(vest(path / "design.mat"), vest(path / "design.con"))
    reg = path / "reg/example_func2standard.mat"
    return dict(
        subject=folder.name,
        model=model,
        run=run,
        prewhiten=int(setting(fsf, "fmri(prewhiten_yn)")),
        noest=all("--noest" in cmd.split() for cmd in film),
        identity_link=reg.is_symlink() and reg.readlink().name == "ident.mat",
        input_under_bids="/bids/" in setting(fsf, "feat_files(1)"),
        subj_evs=all("subj_feedback" in f for f in files),
        duration_min=durations.min(),
        duration_max=durations.max(),
        n=len(durations),
        noise_run=design_noise([w])[OFF].mean(),
    ), w


def scan(project, out):
    folders = sorted((project / "derivatives/fsl").glob("sub-*"))
    check(len(folders) == 19, "Check cohort")
    out.mkdir(mode=0o700)
    results = []
    for folder in folders:
        for model in MODELS:
            runs = []
            for r in (1, 2):
                try:
                    runs.append(audit(project, folder, model, r))
                except Exception as exc:
                    print(folder.name, model, r, repr(exc), flush=True)
                    results.append(dict(subject=folder.name, model=model, run=r, status="review"))
            for row, _ in runs:
                if len(runs) == 2:
                    row["noise_pooled"] = design_noise([w for _, w in runs])[OFF].mean()
                results.append(dict(**row, status="verified"))
        print(folder.name, len(results), flush=True)
        pd.DataFrame(results).to_csv(out / "archive.tsv", sep="\t", index=False, na_rep="n/a")
    check(
        all(row["status"] == "verified" for row in results), "Review unresolved historical designs"
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("out", type=Path)
    scan(**vars(parser.parse_args()))
