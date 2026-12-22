"""Estimate pairwise feedback pixel distances without saving fonts or glyph images."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont, features
from scipy.spatial.distance import pdist

from feedback import TASKS, check


def glyph(symbol, regular, bold):
    # CardGameTask.m measures regular text, then switches to bold for DrawText.
    # The constant background cancels in pairwise differences.
    image = Image.new("L", (216, 216))
    x0, y0, x1, y1 = regular.getbbox(symbol)
    origin = (108 - (x1 - x0) // 2, 108 - (y1 - y0) // 2)
    ImageDraw.Draw(image).text(origin, symbol, fill=255, font=bold)
    return np.asarray(image, dtype=float).ravel() / 255


def model(font):
    regular, bold = [ImageFont.truetype(str(font), 50, index=i) for i in (0, 1)]
    check(
        regular.getname() == ("Helvetica", "Regular") and bold.getname() == ("Helvetica", "Bold"),
        "Expected Helvetica regular/bold collection",
    )
    tasks = {}
    for task, alphabet in TASKS.items():
        pixels = np.stack([glyph(symbol, regular, bold) for symbol in alphabet])
        rms = pdist(pixels) / np.sqrt(pixels.shape[1])
        check(rms.min() > 0, "Indistinguishable glyphs")
        tasks[task] = dict(alphabet=alphabet, rms=rms.tolist())
    return dict(
        font_sha256=hashlib.sha256(font.read_bytes()).hexdigest(),
        pillow=PIL.__version__,
        freetype=features.version("freetype2"),
        tasks=tasks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = model(args.font)
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2)
