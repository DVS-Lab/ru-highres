"""Vector artwork from externally supplied, frozen aggregate tables."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import resvg_py
from PIL import Image, ImageChops

INK = "#151515"
POINT = ("#006C86", "circle")
LETTER = ("#BC4D0C", "square")
DARK = (INK, "diamond")
LIGHT = ("#676971", "square")
PROB = ("#51469A", "diamond")
UPDATE = ("#007C58", "triangle")
ROI = ["ventral", "dorsal", "anterior", "posterior", "V1V2"]
LABELS = ["VS", "DS", "AH", "PH", "V1/V2*"]
WIDTH = 510


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def one(rows, **kwargs):
    matches = [x for x in rows if all(x[k] == str(v) for k, v in kwargs.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one match, found {len(matches)} for {list(kwargs)}")
    return matches[0]


def bounds(row, keys=("mean", "low", "high")):
    m, lower, h = (float(row[k]) for k in keys)
    if not all(map(math.isfinite, [m, lower, h])) or not lower <= m <= h:
        raise ValueError("Invalid interval")
    return m, lower, h


def verify(path):
    for line in (path / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        f = (path / name).resolve()
        if (
            not f.is_relative_to(path.resolve())
            or hashlib.sha256(f.read_bytes()).hexdigest() != h
        ):
            raise ValueError("Release hash mismatch")


def load(folder):
    verify(folder)
    data = {p.stem: records(p) for p in (folder / "tables").glob("*.tsv")}
    for r in records(folder / "figures" / "plotted.tsv"):
        if not r["figure"].startswith("0"):
            continue
        i = int(r["row"]) - 2
        if i < 0 or not math.isclose(
            float(data[r["table"]][i][r["column"]]),
            float(r["value"]),
            rel_tol=1e-11,
            abs_tol=1e-12,
        ):
            raise ValueError("Plotted value mismatch")
    return data


class Canvas:
    def __init__(self, height):
        self.svg = ET.Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            width="180mm",
            height=f"{height * 180 / WIDTH:.5f}mm",
            viewBox=f"0 0 {WIDTH} {height}",
            fill=INK,
        )
        self.layer = self.svg
        self.el("rect", x=0, y=0, width=WIDTH, height=height, fill="white")

    def group(self, key):
        self.layer = ET.SubElement(self.svg, "g", id=key)

    def el(self, tag, **attrs):
        return ET.SubElement(
            self.layer,
            tag,
            {
                k.replace("_", "-"): f"{v:.5f}" if isinstance(v, float) else str(v)
                for k, v in attrs.items()
            },
        )

    def text(self, x, y, label, size=9, align="middle", bold=False, rot=0):
        a = self.el(
            "text",
            x=x,
            y=y,
            text_anchor=align,
            font_size=size,
            font_family="Arial, Liberation Sans, sans-serif",
            font_weight="bold" if bold else "normal",
        )
        if rot:
            a.set("transform", f"rotate({rot} {x} {y})")
        a.text = str(label)

    def line(self, x1, y1, x2, y2, c=INK, w=0.72):
        self.el("line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=c, stroke_width=w)

    def symbol(self, x, y, style, open_mark=False):
        c, shape = style
        params = dict(fill="white" if open_mark else c, stroke=c, stroke_width=1.1)
        if shape == "circle":
            self.el("circle", cx=x, cy=y, r=2.65, **params)
        elif shape == "square":
            self.el("rect", x=x - 2.35, y=y - 2.35, width=4.7, height=4.7, **params)
        else:
            pts = (
                [(0, -3.35), (3.35, 0), (0, 3.35), (-3.35, 0)]
                if shape == "diamond"
                else [(0, -3.6), (3, 2.5), (-3, 2.5)]
            )
            self.el(
                "polygon",
                points=" ".join(f"{x + a:.4f},{y + b:.4f}" for a, b in pts),
                **params,
            )

    def key(self, x, y, style, label, open_mark=False):
        self.symbol(x, y, style, open_mark)
        self.text(x + 7, y + 3, label, 9, "start")

    def panel(self, x, y, label):
        self.group(label)
        self.text(x, y, label, 15, "start", True)

    def error(self, x, y, a, b, style, vertical=False, open_mark=False):
        c = style[0]
        if vertical:
            self.line(x, a, x, b, c, 1)
            for z in [a, b]:
                self.line(x - 2.45, z, x + 2.45, z, c, 1)
        else:
            self.line(a, y, b, y, c, 1)
            for z in [a, b]:
                self.line(z, y - 2.4, z, y + 2.4, c, 1)
        self.symbol(x, y, style, open_mark)


def axis(pos, span, lo, hi):
    def project(v):
        if not lo <= v <= hi:
            raise ValueError("Axis clips observations")
        return pos + span * (v - lo) / (hi - lo)

    return project


def forest(c, x, w, top, base, domain, ticks, label, labels, series, styles):
    scale = axis(x, w, *domain)
    c.line(x, base, x + w, base)
    c.line(scale(0), top, scale(0), base, INK, 0.92)
    for tick in ticks:
        p = scale(tick)
        c.line(p, base, p, base + 3.4)
        c.text(p, base + 14, f"{tick:g}".replace("-", "−"), 8.6)
    c.text(x + w / 2, base + 29, label, 9.6)
    for i, (name, obs) in enumerate(zip(labels, series, strict=True)):
        y = top + (i + 0.5) * (base - top) / len(labels)
        c.text(x - 6, y + 3, name, 9, "end")
        for j, (r, s) in enumerate(zip(obs, styles, strict=True)):
            m, a, b = map(scale, bounds(r))
            c.error(m, y + 9 * (j - (len(obs) - 1) / 2), a, b, s)


def choice(data, schedule, group):
    c = Canvas(334)
    for j, (game, name, style) in enumerate(
        [("points", "Points", POINT), ("letters", "Letters", LETTER)]
    ):
        x = 3 + 255 * j
        c.panel(x, 16, "AB"[j])
        c.text(x + 128, 15, name, 11, "middle", True)
        for q, lab in enumerate(["Choice", "Delay", "Feedback", "Interval"]):
            u = x + 39 + 58 * q
            c.text(u, 31, lab)
            c.text(u, 73, schedule["timing"][q], 8.6)
            if q < 3:
                k = u + 29
                c.line(k - 6, 50, k + 6, 50)
                c.el(
                    "path",
                    d=f"M{k + 2} 47 l4 3 -4 3",
                    stroke=INK,
                    stroke_width=0.8,
                    fill="none",
                )
            if q == 0:
                for n in range(3):
                    c.el(
                        "rect",
                        x=u - 19 + 13.5 * n,
                        y=42,
                        width=10.5,
                        height=16,
                        rx=1,
                        stroke=INK,
                        stroke_width=1.6 if n == 1 else 0.62,
                        fill="#dddddd" if n == 1 else "white",
                    )
            elif q == 2:
                c.el(
                    "circle",
                    cx=u,
                    cy=50,
                    r=10.5,
                    stroke=INK,
                    stroke_width=0.9,
                    fill="white",
                )
                c.text(u, 54, schedule[game]["example"], 11, bold=True)
            else:
                c.text(u, 55, "+", 15)
        block = schedule[game]
        if len(block["outcomes"]) != 4 or len(block["probabilities"]) != 3:
            raise ValueError("Deck specification")
        c.line(x + 18, 97, x + 236, 97, w=0.6)
        c.text(x + 42, 93, "Deck", 9, bold=True)
        for k, v in enumerate(block["outcomes"]):
            c.text(x + 87 + 42 * k, 93, v, 9, bold=True)
        for d, row in enumerate(block["probabilities"]):
            if len(row) != 4 or sum(row) != 100 or min(row) < 0:
                raise ValueError("Schedule totals")
            c.text(x + 42, 108 + 13 * d, d + 1)
            for k, v in enumerate(row):
                c.text(x + 87 + 42 * k, 108 + 13 * d, f"{v}%")
        c.panel(x, 161, "CD"[j])
        c.key(x + 76, 157, style, "Observed", True)
        c.key(x + 159, 157, style, "Fitted")
        ymap = axis(280, -106, 0, 0.6)
        c.line(x + 47, 174, x + 47, 280)
        c.line(x + 47, 280, x + 237, 280)
        c.text(x + 10, 227, "P(repeat choice)", 9.5, rot=-90)
        for t in range(7):
            y = ymap(t / 10)
            c.line(x + 44, y, x + 47, y)
            c.text(x + 40, y + 3, f"{t / 10:g}", 8.6, "end")
        levels = (
            sorted(set(sum(block["probabilities"], []))) if j else block["outcomes"]
        )
        if len(levels) != 4:
            raise ValueError("Outcome levels")
        for k, level in enumerate(levels, 1):
            r = one(data["stay_margins"], spec="schedule", game=game, level=k)
            counts = one(
                data["counts"],
                group=group,
                task=["affective", "informative"][j],
                level=float(k),
            )
            if counts["adjacent"] != r["pairs"]:
                raise ValueError("Pair denominator")
            xx = x + 47 + (k - 0.5) * 47.5
            c.line(xx, 280, xx, 283)
            c.text(xx, 294, str(level) + ("%" if j else ""), 9)
            c.text(xx, 307, r["pairs"], 8.5)
            for i, keys in enumerate(
                [("equal", "equal_low", "equal_high"), ("predicted", "low", "high")]
            ):
                m, lower, h = map(ymap, bounds(r, keys))
                c.error(xx + 9 * i - 4.5, m, lower, h, style, True, i == 0)
        c.text(x + 47, 307, "Pairs", 8.5, "end")
        c.text(
            x + 142, 326, ["Points received", "Letter probability given deck"][j], 9.6
        )
    return c


def paired(data, group, motion, number):
    c = Canvas(225)

    def get(region, metric):
        if number == 2:
            return one(
                data["reward"], group=group, model=motion, roi=region, metric=metric
            )
        return one(
            data["rsa"],
            sample=group,
            terms=motion,
            model="programmed",
            region=region,
            metric=metric,
        )

    panels = {
        2: [
            (
                ("act", "ict"),
                ("Points", "Letters"),
                (POINT, LETTER),
                (-0.55, 1.05),
                [-0.5, 0, 0.5, 1],
                "Feedback coefficient (% signal scale)",
            ),
            (
                ("shrink_centered_task", "matched"),
                ("All trials", "Matched counts"),
                (DARK, LIGHT),
                (-0.075, 0.175),
                [-0.05, 0, 0.05, 0.1, 0.15],
                "Crossvalidated distance per voxel",
            ),
        ],
        3: [
            (
                ("pooled_D", "independent_D"),
                ("Pooled runs", "Separate runs"),
                (LIGHT, DARK),
                (-0.04, 0.33),
                [0, 0.1, 0.2, 0.3],
                "Within − across games (Δr)",
            ),
            (
                ("diagonal_trend_affective", "diagonal_trend_informative"),
                ("Points", "Letters"),
                (POINT, LETTER),
                (-0.5, 0.5),
                [-0.5, -0.25, 0, 0.25, 0.5],
                "Correlation of similarity with level",
            ),
        ],
    }
    for j, (metrics, keys, styles, domain, ticks, label) in enumerate(panels[number]):
        x = 3 + j * 255
        c.panel(x, 16, "AB"[j])
        for i, key in enumerate(keys):
            c.key(x + 54 + 88 * i, 12, styles[i], key)
        forest(
            c,
            x + 40,
            199,
            26,
            187,
            domain,
            ticks,
            label,
            LABELS,
            [[get(r, m) for m in metrics] for r in ROI],
            styles,
        )
    return c


def transfer(data, group, motion):
    c = Canvas(255)

    def get(r, m):
        return one(
            data["transfer"],
            group=group,
            model=motion,
            spec="primary",
            direction="both",
            roi=r,
            metric=m,
        )

    c.panel(3, 16, "A")
    c.key(51, 12, PROB, "Letter probability (P)")
    c.key(51, 26, UPDATE, "Unsigned belief update (U)")
    forest(
        c,
        43,
        192,
        39,
        218,
        (-0.1, 0.12),
        [-0.1, -0.05, 0, 0.05, 0.1],
        "Cross-game prediction (partial r)",
        LABELS,
        [[get(r, m) for m in ["P", "U"]] for r in ROI],
        [PROB, UPDATE],
    )
    c.panel(258, 16, "B")
    c.text(402, 21, "(P − U)₁ − (P − U)₂", 10)
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), None, (0, 4), (2, 4)]
    names = []
    series = []
    for pair in pairs:
        if pair:
            a, b = pair
            label = LABELS[a] + " − " + LABELS[b]
            key = ROI[a] + "-" + ROI[b]
            value = float(get(ROI[a], "T")["mean"]) - float(get(ROI[b], "T")["mean"])
            if not math.isclose(value, float(get(key, "T")["mean"]), abs_tol=1e-10):
                raise ValueError("Pair direction")
        else:
            label = "Str − Hip"
            key = "str-hip"
        names.append(label)
        series.append([get(key, "T")])
    forest(
        c,
        319,
        181,
        39,
        218,
        (-0.2, 0.25),
        [-0.2, -0.1, 0, 0.1, 0.2],
        "Regional difference in P − U",
        names,
        series,
        [DARK],
    )
    return c


def raster(path, width):
    raw = resvg_py.svg_to_bytes(
        svg_path=str(path), dpi=254, width=width, background="#ffffff"
    )
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    if image.width != width:
        raise ValueError("Renderer width")
    return image


def export(c, path, dpi, preview=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(c.svg).write(path, encoding="utf-8", xml_declaration=True)
    image = raster(path, math.ceil(dpi * 180 / 25.4))
    dest = path.with_suffix(".tiff")
    image.save(dest, compression="tiff_lzw", dpi=(dpi, dpi))
    with Image.open(dest) as check:
        if (
            check.mode != "RGB"
            or check.tag_v2[258] != (8, 8, 8)
            or check.tag_v2[259] != 5
            or check.tag_v2[296] != 2
            or tuple(check.info["dpi"]) != (dpi, dpi)
            or ImageChops.difference(check, image).getbbox()
        ):
            raise ValueError("TIFF verification")
    print(path.name, image.size)
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
        raster(path, 2400).save(preview / path.with_suffix(".png").name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["release", "schedule", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--cohort", required=True)
    p.add_argument("--motion", required=True)
    p.add_argument("--preview", type=Path)
    p.add_argument("--dpi", type=int, choices=[600, 1200], default=1200)
    a = p.parse_args()
    data = load(a.release)
    figures = [
        choice(data, json.loads(a.schedule.read_text()), a.cohort),
        paired(data, a.cohort, a.motion, 2),
        paired(data, a.cohort, a.motion, 3),
        transfer(data, a.cohort, a.motion),
    ]
    for i, c in enumerate(figures, 1):
        export(c, a.output / f"Figure_{i:02}.svg", a.dpi, a.preview)


if __name__ == "__main__":
    main()
