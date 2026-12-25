"""Reassign archived event labels only, preserving designs, errors and timing."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.linalg import block_diag

from archived_design import MODELS, setting, vest
from geometry import operating, evaluate, moments
from prepare import digest, js
from recovery import expectation
from simulate_rsa import phases
from recovery import project

W, A, LEGACY = [Path(os.environ[k]) for k in ("W", "A", "LEGACY")]
SPECS = ("original", "shuffled", "balanced", "observed_skew", "reverse", "both_skew")
ROOT = W / "counter"


def allocate(n, skew):
    m = np.array([0.1, 0.2, 0.3, 0.4] if skew else [0.25] * 4) * n
    a = m.astype(int)
    a[np.argsort(a - m, kind="stable")[: n - a.sum()]] += 1
    return np.repeat(np.arange(4), a)


def design(sub, name, run, rng, where):
    tag, num, _ = MODELS[name]
    feat = (
        LEGACY
        / "derivatives/fsl"
        / sub
        / f"L1_task-{tag}_model-{num}_run-{run:02}.feat"
    )
    x = vest(feat / "design.mat")
    ref = pd.read_csv(A / "residuals" / sub / "verified.tsv", sep="\t")
    assert (
        digest(feat / "design.mat")
        == ref[(ref.model == name) & (ref.run == run)].design_sha256.item()
    )
    inputs = [feat / "design.mat", feat / "design.fsf"]
    fsf = (feat / "design.fsf").read_text()
    rows = []
    levels = []
    for k in range(1, int(setting(fsf, "fmri(evs_orig)")) + 1):
        if k > 4 and setting(fsf, f"fmri(shape{k})") == "10":
            continue  # Disabled empty event, no file on runs without a miss.
        src = setting(fsf, f"fmri(custom{k})")
        f = LEGACY / "EVfiles" / src.split("/EVfiles/")[-1]
        inputs.append(f)
        new = where / f"ev{k}.txt"
        fsf = fsf.replace(src, str(new))
        if k <= 4:
            a = np.loadtxt(f, ndmin=2)
            rows.extend(a)
            levels.extend([k - 1] * len(a))
        else:
            new.write_bytes(f.read_bytes())
    (where / "model.fsf").write_text(fsf)
    lut = np.argsort(np.asarray(rows)[:, 0])
    events = np.array(rows)[lut]
    actual = np.array(levels)[lut]
    perm = rng.permutation(len(lut))
    weights = []
    for spec in SPECS:
        if spec in ("original", "shuffled"):
            labels = actual if spec == "original" else actual[perm]
        else:
            skew = (
                spec == "both_skew"
                or (spec == "observed_skew" and tag == "inf")
                or (spec == "reverse" and tag == "aff")
            )
            labels = allocate(len(lut), skew)[perm]
        for k in range(4):
            np.savetxt(where / f"ev{k + 1}.txt", events[labels == k], fmt="%.10g")
        subprocess.run(
            [os.environ["FSLDIR"] + "/bin/feat_model", "model"],
            check=True,
            cwd=where,
            capture_output=True,
        )
        z = vest(where / "model.mat")[:, :4]
        if spec == "original":
            np.testing.assert_allclose(z, x[:, :4], atol=2e-6)
        mat = np.column_stack([z, x[:, 4:]])
        w = np.linalg.pinv(mat - mat.mean(0), rcond=1e-8)[:4]
        weights.append(w / np.linalg.norm(w, axis=1, keepdims=True))
    return np.stack(weights), [digest(f) for f in inputs]


def stage(job):
    i, s = job
    folder = ROOT / str(i)
    folder.mkdir(exist_ok=True)
    for j, (name, k) in enumerate(
        (t, r) for t in ("points", "letters_other") for r in (1, 2)
    ):
        dest = folder / f"weights{j}.npz"
        if dest.exists():
            continue
        ws, hashes = design(
            s, name, k, np.random.default_rng([261227, 15, i, j]), folder
        )
        with np.load(A / "residuals" / s / f"{name}_{k}.npz") as ref:
            np.testing.assert_allclose(ws[0], ref["w"], atol=2e-6)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, weights=ws, hashes=hashes)
        tmp.replace(dest)
    return i


def worker(job):
    i, s = job
    mask = np.load(A / "maps1" / f"{s}.npz")["dorsal"]
    rng = np.random.default_rng([261227, 16, i])
    noise = []
    pred = []
    for j, (name, k) in enumerate(
        (t, r) for t in ("points", "letters_other") for r in (1, 2)
    ):
        ws = np.load(ROOT / str(i) / f"weights{j}.npz")["weights"]
        e = np.load(A / "residuals" / s / f"{name}_{k}.npz")["e"][:, mask].astype(float)
        noise.append((ws.reshape(-1, len(e)), e))
        pred.append([expectation(w, e) for w in ws])
    prediction = np.stack(
        [evaluate(block_diag(*blocks))[:4] for blocks in zip(*pred, strict=True)]
    )
    blocks = []
    for _ in range(40):
        maps = [
            project(w, e, phases(rng, 50, len(e))).reshape(50, len(SPECS), 4, -1)
            for w, e in noise
        ]
        x = np.concatenate(maps, axis=2)
        gram = moments(x, np.zeros((x.shape[-1], 1)))[0]
        blocks.append(evaluate(gram)[..., :4])
    return prediction, np.concatenate(blocks)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    jobs = list(enumerate(js(W / "groups.json")["archive"]))
    if "--pilot" in sys.argv:
        jobs = jobs[:1]
    with ProcessPoolExecutor(5) as pool:
        for i in pool.map(stage, jobs):
            print("frozen", i, flush=True)
    if len(jobs) == 1:
        sys.exit()
    with ProcessPoolExecutor(12) as pool:
        pred, data = zip(*pool.map(worker, jobs), strict=True)
    y = np.stack(data, axis=-1)
    means = np.mean(pred, axis=0)
    rows = []
    for j, spec in enumerate(SPECS):
        for k, metric in enumerate(
            ["pooled_D", "pooled_G", "independent_D", "independent_G"]
        ):
            rows.append(
                dict(
                    scenario=spec,
                    metric=metric,
                    prediction=means[j, k],
                    **operating(y[:, j, k], 0.0),
                )
            )
    pd.DataFrame(rows).to_csv(W / "export/counter.tsv", sep="\t", index=False)
