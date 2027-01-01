"""Prepare aggregate slices on the analysis host, then render with publication tools.

For extraction use the slab analysis environment. For drawing add publication to
PYTHONPATH and install the publication rendering requirements. Supply a private
destination in each step. Keep the aggregate slice archive out of version control.
"""

import argparse
import base64
from io import BytesIO
import os
from pathlib import Path

import numpy as np
from PIL import Image

TITLES = (
    ("Point", "feedback"),
    ("Letter", "feedback"),
    ("Points", "minus letters"),
    ("Point magnitude", "slope"),
    ("Expectedness", "slope"),
    ("Monetary gains", "minus losses"),
)
N_SLICES = 6


def slices(support, peaks):
    """Include the leading peak of each nonempty map and fill gaps by coverage."""
    weights = support.sum(axis=(0, 1)).astype(float)
    if (weights > 0).sum() < N_SLICES:
        raise ValueError("Insufficient display coverage")
    # Distances are measured along the cumulative distribution of mask volume.
    pos = (weights.cumsum() - 0.5 * weights) / weights.sum()
    chosen = set(peaks)
    while len(chosen) < N_SLICES:
        edges = np.r_[0, pos[sorted(chosen)], 1]
        gap = np.abs(pos[:, None] - edges[None, :]).min(1)
        chosen.add(int(np.argmax(np.where(weights > 0, gap, -1))))
    return np.array(sorted(chosen))


def extract(maps, folder, out):
    import nibabel as nib
    import pandas as pd
    from feedback import check
    from group_searchlight import SPACE, template
    from slab import NAMES

    table = pd.read_csv(maps / "export" / "slab_peaks.csv")
    ref = nib.load(template(folder))
    brain = ref.get_fdata() > 0.5

    def load(f):
        img = nib.load(f)
        check(
            img.shape == ref.shape and np.allclose(img.affine, ref.affine),
            "Different grid",
        )
        return img.get_fdata()

    t1 = load(folder / f"tpl-{SPACE}_res-02_T1w.nii.gz")
    anatomy = np.where(brain, t1, 0) / np.percentile(t1[brain], 99.8)
    stats, masks, levels = [], [], []
    for k, name in enumerate(NAMES):
        t = load(maps / f"{name}_t.nii.gz")
        p = load(maps / f"{name}_p_fwe.nii.gz")
        mask = np.isfinite(t)
        check(
            np.array_equal(mask, np.isfinite(p)),
            "Different statistic and probability support",
        )
        if 0 < k < 5:
            check(np.array_equal(mask, masks[0]), "Main masks differ")
        rows = table[table.contrast == name]
        top = rows.iloc[0]
        check(
            top["n"] == (17 if k == 5 else 19) and mask.sum() == top.mask_voxels,
            "Coverage",
        )
        shown = np.where(p <= 0.05, t, 0)
        check(
            (shown > 0).sum() == top.positive_voxels
            and (shown < 0).sum() == top.negative_voxels,
            "Surviving voxel counts differ",
        )
        if top.components:
            mm = rows[["x", "y", "z"]].to_numpy()
            u = nib.affines.apply_affine(np.linalg.inv(ref.affine), mm)
            np.testing.assert_allclose(u, np.round(u), atol=1e-5)
            index = tuple(np.rint(u).astype(int).T)
            np.testing.assert_allclose(shown[index], rows.t)
            np.testing.assert_allclose(p[index], rows.p_fwe)
            levels.append(index[2][0])
        masks.append(mask)
        stats.append(shown)
    ids = slices(np.logical_or.reduce(masks), levels)
    z = ref.affine[2, 2] * ids + ref.affine[2, 3]
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            anatomical=np.clip(anatomy[:, :, ids], 0, 1),
            masks=np.stack(masks)[:, :, :, ids],
            shown=np.stack(stats)[:, :, :, ids],
            z=z,
            counts=np.count_nonzero(stats, axis=(1, 2, 3)),
            limit=max(4, 2 * np.ceil(np.max(np.abs(stats)) / 2)),
        )
    print("Axial levels in MNI mm", z.tolist())


def raster(c, image, x, y, w, h):
    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    node = c.el("image", x=x, y=y, width=w, height=h)
    node.set("{http://www.w3.org/1999/xlink}href", data)


def color(v):
    a, b = ([32, 79, 190], [86, 255, 255]) if v < 0 else ([189, 37, 5], [255, 248, 77])
    rgb = np.rint(np.array(a) + abs(v) * (np.array(b) - a)).astype(int)
    return "#" + "".join(f"{k:02x}" for k in rgb)


def overlay(c, mask, v, x, y, scale, limit):
    # Group voxel polygons of the same color. Preserve original voxel boundaries.
    paths = {}
    for j, i in np.argwhere(v != 0):
        shade = color(v[j, i] / limit)
        paths.setdefault(shade, []).append(f"M{i} {j}h1v1h-1z")
    transform = f"translate({x} {y}) scale({scale})"
    for shade, commands in paths.items():
        c.el(
            "path",
            d="".join(commands),
            fill=shade,
            transform=transform,
            shape_rendering="crispEdges",
        )
    # Draw only the coverage boundary, never a contour of uncorrected statistics.
    edge = []
    for j, i in np.argwhere(np.diff(mask, axis=0, prepend=False, append=False)):
        edge.append(f"M{i} {j}h1")
    for j, i in np.argwhere(np.diff(mask, axis=1, prepend=False, append=False)):
        edge.append(f"M{i} {j}v1")
    if edge:
        c.el(
            "path",
            d="".join(edge),
            fill="none",
            stroke="#ffffff",
            stroke_width=0.37 / scale,
            transform=transform,
        )


def draw(data):
    from figures import Canvas

    anat, masks, stats, z, totals = [
        data[k] for k in ("anatomical", "masks", "shown", "z", "counts")
    ]
    limit = float(data["limit"])
    if (
        len(z) != N_SLICES
        or masks.shape != stats.shape
        or stats.shape != (6, *anat.shape)
        or np.any(stats[~masks])
        or not np.all(np.diff(z) > 0)
        or np.max(np.abs(stats)) > limit
    ):
        raise ValueError("Inconsistent images")
    x0, y0, width = 96, 18, 68
    scale = width / anat.shape[0]
    height = scale * anat.shape[1]
    gap = 1
    bottom = y0 + 6 * (height + gap)
    c = Canvas(bottom + 35)
    c.group("coordinates")
    c.text(3, 11.7, "MNI z (mm)", 9.2, "start", True)
    for j, mm in enumerate(z):
        label = f"{mm:g}".replace("-", "−")
        c.text(x0 + j * (width + gap) + width / 2, 11.7, label, 9.2, bold=True)
    for i, (first, second) in enumerate(TITLES):
        y = y0 + i * (height + gap)
        letter = "ABCDEF"[i]
        c.panel(3, y + 17, letter)
        c.text(3, y + 32, first, 10, "start", True)
        c.text(3, y + 43.5, second, 10, "start", True)
        c.text(3, y + 58, "n = 17" if i == 5 else "n = 19", 9, "start")
        total = int(totals[i])
        c.text(
            3, y + 69.5, f"{total:,} voxel" + ("" if total == 1 else "s"), 9, "start"
        )
        for j in range(N_SLICES):
            x = x0 + j * (width + gap)
            mask = masks[i, :, :, j].T[::-1]
            t = stats[i, :, :, j].T[::-1]
            grey = np.rint(anat[:, :, j].T[::-1] * np.where(mask, 210, 115)).astype(
                "uint8"
            )
            c.group(f"{letter}-anatomy-{j + 1}")
            raster(c, grey, x, y, width, height)
            c.group(f"{letter}-map-{j + 1}")
            overlay(c, mask, t, x, y, scale, limit)
            if i == 0 and j == 0:
                for xx, name in [(x + 6, "L"), (x + width - 6, "R")]:
                    c.text(xx, y + 10, name, 8.5, bold=True)
                    c.layer[-1].set("fill", "#ffffff")
    c.group("legend")
    c.el("rect", x=3, y=bottom + 8, width=14, height=10, fill="#393939")
    c.el(
        "rect",
        x=6,
        y=bottom + 10.3,
        width=8,
        height=5.5,
        stroke="white",
        stroke_width=0.7,
        fill="none",
    )
    c.text(22, bottom + 16, "Complete coverage", 9, "start")
    c.text(3, bottom + 29, "Two-sided TFCE, FWE p ≤ .05 per map", 8.6, "start")
    c.text(193, bottom + 16, "Group t", 9.4, "end", True)
    for i in range(300):
        c.el(
            "rect",
            x=199 + i,
            y=bottom + 8,
            width=1.05,
            height=10,
            fill=color((i - 149.5) / 149.5),
        )
    for i, v in enumerate(np.linspace(-limit, limit, 5)):
        c.text(199 + 75 * i, bottom + 29, f"{v:g}".replace("-", "−"), 8.6)
    return c


def render(data, out):
    from figures import export

    with np.load(data, allow_pickle=False) as f:
        fig = draw(f)
    out.mkdir(mode=0o700)
    export(fig, out / "Figure_S2.svg", 600, out)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    source = commands.add_parser("extract")
    for arg in ("maps", "template", "archive"):
        source.add_argument(arg, type=Path)
    output = commands.add_parser("render")
    output.add_argument("archive", type=Path)
    output.add_argument("output", type=Path)
    a = cli.parse_args()
    if a.mode == "extract":
        extract(a.maps, a.template, a.archive)
    else:
        render(a.archive, a.output)
