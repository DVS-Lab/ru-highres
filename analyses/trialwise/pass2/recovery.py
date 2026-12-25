"""Paired signal recovery against the archive and the corrected fixed-design residuals."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
from scipy import fft

from feedback import TASKS
from geometry import directions, evaluate, inject, moments, summarize
from information_levels import add_frequency
from prepare import js
from simulate_rsa import phases, project as four_maps


def project(w, error, z):
    """Restore the level axis after batching four-map blocks for one run."""
    if len(w) % 4:
        raise ValueError("Expected blocks of four levels")
    return four_maps(w, error, z).reshape(len(z), len(w), error.shape[1])


def fixed_gls(x, y):
    """Feasible AR1 common to an ROI. Return linear operator on unwhitened data."""
    design = np.column_stack([x, np.ones(len(x))])
    error = y - design @ (np.linalg.pinv(design) @ y)
    ar = np.clip(np.sum(error[1:] * error[:-1]) / np.sum(error[:-1] ** 2), -0.85, 0.85)
    filt = np.eye(len(x)) - ar * np.eye(len(x), k=-1)
    filt[0, 0] = np.sqrt(1 - ar**2)
    operator = np.linalg.pinv(filt @ design) @ filt
    return operator, y - design @ (operator @ y), ar, filt, design


def expectation(w, e):
    """Exact phase-averaged centered error inner product per voxel, Parseval normalization."""
    power = (abs(fft.fft(e - e.mean(1, keepdims=True), axis=0)) ** 2).mean(1)
    f = fft.fft(w)
    return ((f * power) @ f.conj().T).real / len(e) ** 2


def simulate(job):
    archive, idx, sub, draws, root, out = job
    dest = out / f"{archive}_{idx}.npz"
    if dest.exists():
        return
    folder = root / sub
    regions = ["dorsal", "ventral"]
    dataset = root / (sub + ".npz") if archive else folder / "regions.npz"
    with np.load(dataset) as g:
        masks = [g[r] for r in regions]
    rng = np.random.default_rng([261225, 300 + archive, idx])
    blocks = [[], []]
    audit = []
    for j, (task, run) in enumerate((t, i) for t in TASKS for i in (1, 2)):
        if archive:
            f = (
                Path(os.environ["A"])
                / "residuals"
                / sub
                / f"{('points', 'letters_other')[j // 2]}_{run}.npz"
            )
            raw = np.load(f)
        else:
            key = f"{task}_{run}"
            raw = np.load(folder / (key + "_fit.npz"))
            frame = pd.read_csv(folder / (key + ".tsv"), sep="\t")
            k = len(frame)
            levels = (
                frame.points if j < 2 else np.rint(add_frequency(frame).programmed * 10)
            )
            codes = np.arange(1, 5)[:, None] == levels.to_numpy()[None]
            weights = codes / codes.sum(1, keepdims=True)
        for r, mask in enumerate(masks):
            if archive:
                w = raw["w"]
                e = raw["e"][:, mask].astype(float)
                np.testing.assert_allclose(w @ e, 0, atol=1e-4)
                ar = 0.0
                film = np.nan
            else:
                y = raw["y"][:, mask].astype(float)
                fit, e, ar, filt, x = fixed_gls(raw["x"], y)
                w = weights @ fit[:k]
                actual = weights @ np.load(folder / f"{key}_24.npy")[:, mask]
                film = np.corrcoef((w @ y).ravel(), actual.ravel())[0, 1]
            cov = expectation(w, e)
            blocks[r].append((w, e, cov))
            # Explicit full time-domain refit check, with design nuisance columns retained.
            z = phases(rng, 1, len(e))
            rotated = fft.irfft(fft.rfft(e, axis=0) * z.T, n=len(e), axis=0)
            fast = project(w, e, z)[0]
            if archive:
                slow = w @ rotated
            else:
                s = np.linspace(-1, 1, 4)[:, None] * np.ones((1, mask.sum()))
                slow = (
                    weights
                    @ np.linalg.lstsq(
                        filt @ x,
                        filt @ (rotated + x[:, :k] @ (codes.T @ s)),
                        rcond=None,
                    )[0][:k]
                    - s
                )
            check = np.max(abs(slow - fast))
            if check > 1e-5:
                raise ValueError("Linear replay mismatch")
            audit.append([r, j, ar, film, check])
        raw.close()
    gram = []
    basis = []
    approx = []
    for r, mask in enumerate(masks):
        sigma = np.sqrt(np.mean([np.diag(c) for _, _, c in blocks[r]]))
        pred = np.zeros((16, 16))
        for k, (_, _, c) in enumerate(blocks[r]):
            pred[k * 4 : k * 4 + 4, k * 4 : k * 4 + 4] = c / sigma**2
        approx.append(evaluate(pred))
        basis.append(directions(rng, int(mask.sum())))
        gram.append(sigma)
    res = [[], []]
    truths = [None, None]
    for start in range(0, draws, 50):
        zs = [phases(rng, min(draws - start, 50), len(e)) for _, e, _ in blocks[0]]
        for r in range(2):
            noise = (
                np.concatenate(
                    [
                        project(w, e, z)
                        for (w, e, _), z in zip(blocks[r], zs, strict=True)
                    ],
                    axis=1,
                )
                / gram[r]
            )
            vals = list(inject(*moments(noise, basis[r]), r))
            truths[r] = [v[2] for v in vals]
            res[r].append(np.stack([v[3] for v in vals]))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        data=np.stack([np.concatenate(x, axis=1) for x in res]),
        truth=truths,
        approx=approx,
        audit=audit,
        sigma=gram,
    )
    tmp.replace(dest)


def main():
    a, w = map(Path, [os.environ["A"], os.environ["W"]])
    pilot = "--pilot" in sys.argv
    groups = js(w / "groups.json")
    out = w / ("weak-pilot" if pilot else "weak")
    out.mkdir(exist_ok=True)
    jobs = []
    n = 1 if pilot else 19
    for archive in (0, 1):
        root = a / "maps1" if archive else w / "cache"
        sample = groups["archive" if archive else "screen19"]
        jobs.extend(
            (archive, i, s, 50 if pilot else 2000, root, out)
            for i, s in enumerate(sample[:n])
        )
    with ProcessPoolExecutor(max_workers=16) as pool:
        for j, _ in enumerate(pool.map(simulate, jobs)):
            print("verified", j + 1, flush=True)
    if pilot:
        return
    records = []
    audit = []
    for archive, name in enumerate(("revised_GLS", "archived_t")):
        files = [np.load(out / f"{archive}_{i}.npz") for i in range(n)]
        data = np.stack([f["data"] for f in files], axis=3)
        pred = np.mean([f["approx"] for f in files], axis=0)
        records.extend(summarize(data, files[0]["truth"], name, pred))
        checks = np.concatenate([f["audit"] for f in files])
        for r, roi in enumerate(["DS", "VS"]):
            sub = checks[checks[:, 0] == r]
            audit.append(
                dict(
                    design=name,
                    roi=roi,
                    ar_mean=sub[:, 2].mean(),
                    film_median=np.median(sub[:, 3]),
                    film_min=sub[:, 3].min(),
                    refit_max=sub[:, 4].max(),
                    rms_mean=np.mean([f["sigma"][r] for f in files]),
                )
            )
    pd.DataFrame(records).to_csv(w / "export/weak.tsv", index=False, sep="\t")
    pd.DataFrame(audit).to_csv(w / "export/weak_refits.tsv", index=False, sep="\t")


if __name__ == "__main__":
    main()
