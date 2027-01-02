"""Literal H4 count reading in addition to the archival rank and scheduled bins."""

import numpy as np
from cohorts import frame, groups
from study import A, ICT, roots
from summaries import estimate, holm, save


def tied_order(counts):
    order = np.argsort(counts)
    return (counts[order, None] == counts[None, :]) / np.sum(
        counts[order, None] == counts[None, :], axis=1, keepdims=True
    )


def main():
    regs = ["ventral", "dorsal", "anterior", "posterior"]
    values = []
    ties = []
    for s in groups()["main"]:
        folder = roots()[1] / "cache" / s
        masks = np.load(folder / "regions.npz")
        periods = []
        for j in (1, 2):
            groups4 = []
            for task in (A, ICT):
                d = frame(folder, task, j)
                labels = d.outcome.to_numpy()
                maps = np.load(folder / f"{task}_{j}_24.npy")
                groups4.extend([maps[labels == v].mean(0) for v in sorted(set(labels))])
            counts = np.array([(labels == v).sum() for v in "DKXZ"])
            ties.append(len(set(counts)) < 4)
            coefficients = tied_order(counts)
            h = np.fliplr(np.eye(4)) - np.eye(4)
            group = np.stack(groups4)
            run = []
            for k in regs:
                m = np.corrcoef(group[:, masks[k]])[:4, 4:]
                # Average tied permutations after forming correlations, not the maps.
                ranked = m @ coefficients.T
                run.append(
                    [
                        (h * ranked).sum() / 4,
                        (h * ranked).sum() / np.sqrt(8 * np.square(m - m.mean()).sum()),
                    ]
                )
            periods.append(run)
        values.append(periods)
    a, b = np.stack(values).transpose(1, 0, 2, 3)
    rows = []
    for name, d in (("early", a), ("late", b), ("change", b - a)):
        for i, score in enumerate(("match", "r")):
            part = [
                dict(
                    roi=k,
                    score=score,
                    period=name,
                    tied_runs=sum(ties),
                    **estimate(v, flip=True),
                )
                for k, v in zip(regs, d[:, :, i].T)
            ]
            for item, p in zip(part, holm([r["p"] for r in part])):
                item["holm4"] = p
                item["reverse"] = -item["mean"]
            rows.extend(part)
    save("count_h4", rows)


if __name__ == "__main__":
    main()
