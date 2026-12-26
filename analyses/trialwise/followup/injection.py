"""Sensitivity of the disjoint Pearson statistic under stable game patterns."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t
from cohorts import groups, frame
from feedback import check
from geometry import directions, moments, pattern, evaluate, wilson, STRENGTHS
from recovery import project, expectation, fixed_gls
from simulate_rsa import phases
from study import roots, KEYS, put

ROIS = ("dorsal", "ventral", "anterior", "posterior")
DRAWS = 2000
SIZES = np.arange(5, 255, 5) / 1000


def model_curve(gram, cross):
    rows = [evaluate(gram)[:, 2]]
    for kind, sizes in [("common", [0.15]), ("game", SIZES)]:
        model = pattern(kind, 0)
        stable = model @ model.T
        mixed = cross @ model.T
        mixed = mixed + mixed.swapaxes(-1, -2)
        rows.extend(
            evaluate(gram + size * mixed + size**2 * stable)[:, 2] for size in sizes
        )
    return np.array(rows)


def simulate(job):
    index, f = job
    o, w, *_ = roots()
    dest = o / f"power_{index}.npz"
    if dest.exists():
        return
    # Preserve the earlier DS/VS random stream so overlapping grid points are checkable.
    rng = np.random.default_rng([261225, 300, index])
    masks = np.load(f / "regions.npz")
    blocks = {r: [] for r in ROIS}
    for task, j in KEYS:
        d = frame(f, task, j)
        a = np.arange(1, 5)[:, None] == d.level.to_numpy()
        check(a.any(1).all(), "Empty cell")
        with np.load(f / f"{task}_{j}_fit.npz") as z:
            y, x = z["y"], z["x"]
        for r in ROIS:
            signal = y[:, masks[r]].astype(float)
            fit, e, *_ = fixed_gls(x, signal)
            weights = (a / a.sum(1, keepdims=True)) @ fit[: len(d)]
            blocks[r].append((weights, e, np.diag(expectation(weights, e)).mean()))
            if r in ROIS[:2]:
                phases(rng, 1, len(e))
    sigma = {r: np.sqrt(np.mean([v[2] for v in blocks[r]])) for r in ROIS}
    aux = np.random.default_rng([261241, index])
    basis = {
        r: directions(rng if r in ROIS[:2] else aux, int(masks[r].sum())) for r in ROIS
    }
    vals = []
    for _ in range(DRAWS // 50):
        rot = [phases(rng, 50, len(e)) for _, e, _ in blocks[ROIS[0]]]
        batch = []
        for r in ROIS:
            maps = np.concatenate(
                [project(m, e, p) for (m, e, _), p in zip(blocks[r], rot, strict=True)],
                axis=1,
            )
            batch.append(model_curve(*moments(maps / sigma[r], basis[r])))
        vals.append(batch)
    data = np.concatenate(vals, axis=2)
    # Reproduce earlier DS and VS raw draws, not only group averages.
    with np.load(w / "weak" / f"0_{index}.npz") as z:
        ref = z["data"]
        np.testing.assert_allclose(data[:2, 0], ref[:, 0, :, 2], atol=1e-7)
        for size in (0.05, 0.15, 0.25):
            col = 1 + len(STRENGTHS) + STRENGTHS.index(size)
            np.testing.assert_allclose(
                data[:2, 2 + list(SIZES).index(size)], ref[:, col, :, 2], atol=1e-7
            )
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, d=data, sigma=list(sigma.values()))
    tmp.replace(dest)


def operating(x):
    # Simulation replicate by participant; positive detections only for the grid.
    y = x.mean(1)
    critical = x.std(1, ddof=1) / np.sqrt(x.shape[1]) * t.ppf(0.975, x.shape[1] - 1)
    good = (y > critical).sum()
    lo, hi = wilson(good, len(x))
    return dict(
        draws=len(x),
        n=x.shape[1],
        mean=y.mean(),
        sd=y.std(ddof=1),
        positive=good / len(x),
        low=lo,
        high=hi,
        two_sided=(abs(y) > critical).mean(),
    )


def main():
    o, w, *_ = roots()
    ids = groups()["main"]
    with ProcessPoolExecutor(14) as pool:
        for k, _ in enumerate(
            pool.map(simulate, enumerate(w / "cache" / s for s in ids))
        ):
            print("verified", k + 1, flush=True)
    raw = [np.load(o / f"power_{i}.npz") for i in range(len(ids))]
    values = np.stack([v["d"] for v in raw], axis=-1)
    scale = np.stack([v["sigma"] for v in raw]).mean(0)
    records = []
    for j, roi in enumerate(ROIS):
        for i, size in enumerate([0.0, 0.15, *SIZES]):
            kind = ("null", "common")[i] if i < 2 else "game"
            records.append(
                dict(
                    roi=roi,
                    kind=kind,
                    size=size,
                    rms=size * scale[j],
                    **operating(values[j, i]),
                )
            )
    put("injection", records)


if __name__ == "__main__":
    main()
