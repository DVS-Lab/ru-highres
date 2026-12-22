"""Noise-only Figure 3 replay, conditional on the archived run designs and residuals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import fft

from archive_maps import REGIONS
from archive_noise import MODELS_USED
from feedback import check
from regional import OFF

MEASURES = ("act", "ict", "difference", "average", "across")
METHODS = ("pooled", "separate", "pooling_change")


def phases(rng, n, length):
    # One independent phase per frequency per run, shared across voxels.
    z = np.exp(2j * np.pi * rng.random((n, length // 2 + 1)))
    z[:, 0] = 1
    if length % 2 == 0:
        z[:, -1] = rng.choice([-1, 1], n)
    return z


def project(w, error, z):
    # Apply the transpose of the circular phase operator to the four design
    # rows instead of rotating thousands of voxel time courses for every draw.
    shifted = fft.irfft(fft.rfft(w)[None, :, :] * z[:, None, :].conj(), n=len(error))
    return (shifted.reshape(-1, len(error)) @ error).reshape(len(z), 4, -1)


def unit(x):
    x = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    check(np.all(np.isfinite(norm) & (norm > 0)), "Undefined spatial correlation")
    return x / norm


def measures(a, b, c):
    return np.stack([a - c, b - c, a - b, (a + b) / 2 - c, c], axis=-1)


def score(a, b):
    # Input axes: replicate, run, level, voxel. Exclude matched levels.
    pooled = [unit(x.mean(axis=1)) for x in (a, b)]
    ap, bp = pooled
    pooled_score = measures(
        *[(p @ p.swapaxes(-1, -2))[:, OFF].mean(1) for p in pooled],
        (ap @ bp.swapaxes(-1, -2)).mean((1, 2)),
    )
    x, y = unit(a), unit(b)
    between = (x @ y[:, ::-1].swapaxes(-1, -2)).mean((1, 2, 3))
    separate = measures(
        *[(p[:, 0] @ p[:, 1].swapaxes(-1, -2))[:, OFF].mean(1) for p in (x, y)], between
    )
    return np.stack([pooled_score, separate, pooled_score - separate], axis=1)


def simulate(root, maps, sub, index, draws, seed, out):
    with np.load(maps / f"{sub}.npz") as data:
        masks = [data[roi] for roi in REGIONS]
    items = []
    for model in MODELS_USED:
        for run in (1, 2):
            with np.load(root / sub / f"{model}_{run}.npz") as f:
                items.append((f["w"], f["e"].astype(float), f["t"]))
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    result = np.empty((draws + 1, len(masks), len(METHODS), len(MEASURES)))
    for start in range(0, draws + 1, 32):
        stop = min(draws + 1, start + 32)
        blocks = []
        for w, e, t in items:
            if start == 0:
                np.testing.assert_allclose(w @ e, 0, atol=1e-4)
            z = phases(rng, stop - start, len(e))
            data = project(w, e, z)
            if start == 0:
                data[0] = t
            blocks.append(data)
        for i, mask in enumerate(masks):
            x = np.stack([a[:, :, mask] for a in blocks], axis=1)
            result[start:stop, i] = score(x[:, :2], x[:, 2:])
    check(np.isfinite(result).all(), "Nonfinite surrogate results")
    tmp = out / f"{sub}.tmp.npy"
    np.save(tmp, result)
    tmp.replace(out / f"{sub}.npy")
    print(sub, "complete", draws, flush=True)


def report(group):
    for i, roi in enumerate(REGIONS):
        for j, method in enumerate(METHODS):
            for k, metric in enumerate(MEASURES):
                values = group[:, i, j, k]
                observed = values[0]
                null = values[1:]
                low, high = np.quantile(null, [0.025, 0.975])
                yield dict(
                    roi=roi,
                    method=method,
                    metric=metric,
                    observed=observed,
                    null_mean=null.mean(),
                    null_sd=null.std(ddof=1),
                    low=low,
                    high=high,
                    percentile=100 * np.mean(null <= observed),
                )


def launch(root, maps, out, draws, seed, workers, wait_minutes):
    labels = sorted(p.stem for p in maps.glob("sub-*.npz"))
    check(len(labels) == 19 and draws >= 100 and 1 <= workers <= 8, "Invalid cohort or job size")
    config = dict(
        draws=draws,
        seed=seed,
        subjects=labels,
        root=str(root.resolve()),
        maps=str(maps.resolve()),
        methods=METHODS,
        metrics=MEASURES,
        regions=list(REGIONS),
    )
    out.mkdir(mode=0o700, exist_ok=True)
    manifest = out / "config.json"
    config_text = json.dumps(config, indent=2)
    if manifest.exists():
        check(manifest.read_text() == config_text, "Use a fresh result directory")
    else:
        manifest.write_text(config_text)
    deadline = time.monotonic() + 60 * wait_minutes
    pending = {s for s in labels if not (out / f"{s}.npy").exists()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        while pending:
            for s in sorted(pending):
                marker = root / s / "verified.tsv"
                if not marker.is_file():
                    continue
                rows = pd.read_csv(marker, sep="\t")
                check(
                    len(rows) == 4
                    and (rows.subject == s).all()
                    and set(zip(rows.model, rows.run))
                    == {(m, r) for m in MODELS_USED for r in (1, 2)},
                    "Invalid residual gate",
                )
                jobs.append(pool.submit(simulate, root, maps, s, labels.index(s), draws, seed, out))
                pending.remove(s)
            if pending:
                check(time.monotonic() < deadline, f"Missing verified residuals: {sorted(pending)}")
                time.sleep(20)
        for job in jobs:
            job.result()
    group = np.mean([np.load(out / f"{s}.npy") for s in labels], axis=0)
    check(len(group) == draws + 1 and np.isfinite(group).all(), "Incomplete simulation")
    np.save(out / "cohort.npy", group)
    pd.DataFrame(report(group)).to_csv(out / "summary.tmp", sep="\t", index=False)
    (out / "summary.tmp").replace(out / "summary.tsv")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "maps", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=74921)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wait-minutes", type=int, default=0)
    launch(**vars(parser.parse_args()))
