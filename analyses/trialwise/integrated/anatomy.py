"""Three coverage views plus the registration sensitivity on the verified group grid."""

import os
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from verify import verify, SLAB, BRIDGE, REL, PLANES

PALETTE = dict(
    ventral="#cf487a", dorsal="#497ee6", anterior="#8e59be", posterior="#e4c245"
)


def main():
    root = Path(os.environ["H"])
    o = Path(os.environ["O"])
    dest = o / "anatomy"
    dest.mkdir(exist_ok=True)
    ref, brain, masks, outline = verify(root, Path(os.environ["FSLDIR"]), dest)
    count = np.zeros((97, 115, 97), int)
    for i in range(19):
        d = np.load(root / SLAB / "maps/aligned" / f"main_{i}.npy", mmap_mode="r")
        assert d.shape == (5, *count.shape)
        for v in d[1:]:
            np.testing.assert_array_equal(np.isfinite(d[0]), np.isfinite(v))
        count += np.isfinite(d[0])
    assert (count == 19).any()
    frequency = count[np.ix_(*[(np.arange(n) + 1) // 2 for n in ref.shape])]
    np.testing.assert_array_equal(outline, frequency == 19)
    reference = sitk.ReadImage(ref.get_filename())
    xfm = sitk.ReadTransform(str(root / REL / BRIDGE))
    for name in ("anterior", "posterior"):
        m = sitk.Resample(
            sitk.ReadImage(str(o / (name + ".nii.gz"))),
            reference,
            xfm,
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        masks[name + "3"] = sitk.GetArrayFromImage(m).T > 0
    image = ref.get_fdata()
    scale = np.percentile(image[brain], 99.8)
    for mode in ("anatomy", "frequency", "common", "thirds"):
        fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.55))
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.18, top=0.89, wspace=0.03)
        legend = []
        for ax, (axis, cut, keys) in zip(
            axes, PLANES if mode != "thirds" else (PLANES[1], PLANES[1])
        ):

            def view(a, cut=cut, axis=axis):
                z = a.take(int(cut - ref.affine[axis, 3]), axis=axis).T
                return z[:, ::-1] if axis == 0 else z

            ax.imshow(
                view(np.where(brain, image, np.nan)),
                origin="lower",
                cmap="gray",
                vmin=0,
                vmax=scale,
            )
            ax.set(xlim=(13, 179) if axis else (10, 211), ylim=(16, 163))
            if mode == "frequency":
                c = view(frequency)
                ax.imshow(
                    np.ma.masked_where((c == 0) | ~view(brain), c),
                    origin="lower",
                    cmap="cividis",
                    alpha=0.79,
                    vmin=0,
                    vmax=19,
                    interpolation="nearest",
                )
            if mode == "common":
                ax.contour(
                    view(outline), levels=[0.5], colors=["#ffffff"], linewidths=1.5
                )
                ax.contour(
                    view(outline), levels=[0.5], colors=["#44464f"], linewidths=0.75
                )
            for j, name in enumerate(keys):
                src = name + "3" if mode == "thirds" and ax == axes[1] else name
                a = view(masks[src])
                assert a.any()
                color = PALETTE[name]
                if mode == "frequency":
                    ax.contour(a, levels=[0.5], colors=["#25222c"], linewidths=2.0)
                if mode != "frequency":
                    ax.imshow(
                        np.ma.masked_where(~a, a),
                        origin="lower",
                        cmap=ListedColormap([color]),
                        interpolation="nearest",
                        alpha=0.94,
                    )
                ax.contour(
                    a,
                    levels=[0.5],
                    colors=[color if mode == "frequency" else "white"],
                    linewidths=1 if mode == "frequency" else 0.4,
                )
                if not (mode == "thirds" and ax == axes[1]):
                    legend.append(
                        Patch(
                            color=color,
                            label={
                                "ventral": "VS",
                                "dorsal": "DS",
                                "anterior": "AH",
                                "posterior": "PH",
                            }[name],
                        )
                    )
            title = "Coronal   y = +10 mm" if axis else "Sagittal   x = -26 mm"
            if mode == "thirds":
                title = (
                    "Original split" if ax == axes[0] else "Outer thirds"
                ) + "    x = -26 mm"
            ax.set_title(title, fontsize=10)
            for pos, lab in zip((0.04, 0.96), "LR" if axis else "AP"):
                ax.text(
                    pos,
                    0.1,
                    lab,
                    ha="center",
                    transform=ax.transAxes,
                    fontsize=9,
                    weight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.4),
                )
            ax.axis("off")
        if mode == "frequency":
            bar = fig.colorbar(
                plt.cm.ScalarMappable(norm=Normalize(0, 19), cmap="cividis"),
                cax=fig.add_axes([0.55, 0.108, 0.36, 0.034]),
                orientation="horizontal",
                ticks=[0, 5, 10, 15, 19],
            )
            bar.ax.tick_params(labelsize=7)
            bar.set_label("People with all four runs", fontsize=8, labelpad=1)
        if mode == "common":
            legend.append(Line2D([0], [0], color="#44464f", label="All 19"))
        fig.legend(
            handles=legend,
            loc="lower center",
            bbox_to_anchor=(0.27 if mode == "frequency" else 0.5, 0.035),
            ncol=5,
            frameon=False,
            fontsize=9,
            handlelength=1.1,
        )
        plt.rcParams["svg.fonttype"] = "none"
        for ext, dpi in [("png", 190), ("svg", 400), ("tiff", 600)]:
            fig.savefig(
                dest / f"{mode}.{ext}",
                dpi=dpi,
                **(
                    {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
                ),
            )
        plt.close(fig)
    print("All masks and coverage layers verified")


if __name__ == "__main__":
    main()
