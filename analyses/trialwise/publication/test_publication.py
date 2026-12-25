"""Synthetic aggregate and package checks. Never load a project dataset."""

import hashlib
import xml.etree.ElementTree as ET
import pytest

pytest.importorskip("resvg_py")
pytest.importorskip("lxml")
import figures as art
import word_ranges as word


def test_bounds_and_signed_direction():
    assert art.bounds(dict(mean="-2", low="-3", high="5")) == (-2, -3, 5)
    with pytest.raises(ValueError):
        art.bounds(dict(mean="4", low="-1", high="3"))
    with pytest.raises(ValueError):
        art.bounds(dict(mean="nan", low="-1", high="3"))
    with pytest.raises(ValueError):
        art.axis(0, 10, -1, 2)(-2)
    with pytest.raises(ValueError):
        art.one([{"a": "b"}] * 2, a="b")


def test_source_integrity(tmp_path):
    data = tmp_path / "input.tsv"
    data.write_text("x\nsample\n")
    (tmp_path / "SHA256SUMS").write_text(
        hashlib.sha256(data.read_bytes()).hexdigest() + "  input.tsv\n"
    )
    art.verify(tmp_path)
    data.write_text("x\nchanged\n")
    with pytest.raises(ValueError):
        art.verify(tmp_path)


def test_rendering(tmp_path):
    c = art.Canvas(100)
    c.panel(0, 18, "A")
    art.forest(
        c,
        60,
        350,
        25,
        61,
        (-6, 6),
        [-5, 0, 5],
        "Unit",
        ["Sample"],
        [[dict(mean=-1, low=-3, high=3)]],
        [art.DARK],
    )
    path = tmp_path / "example.svg"
    art.export(c, path, 100)
    root = ET.parse(path)
    assert root.findall(".//{*}text")
    assert not root.findall(".//{*}image")
    assert path.with_suffix(".tiff").exists()


def test_protected_field_and_formatting():
    p = word.w("p")
    head = word.run("From ", word.w("rPr"))
    p.append(head)
    p.append(word.run("the old site "))
    for k in ("begin", "separate", "end"):
        r = word.w("r")
        r.append(word.w("fldChar", fldCharType=k))
        p.append(r)
        if k == "begin":
            field = word.w("r")
            f = word.w("instrText")
            f.text = "ZOTERO_TEST"
            field.append(f)
            p.append(field)
        if k == "separate":
            p.append(word.run("(example)"))
    p.append(word.run(" to the west."))
    old = word.visible(p)
    fields = word.zotero(p)
    with pytest.raises(ValueError):
        word.Editor().replace(p, "No citation.")
    new = "From the new site (example) to the east."
    word.Editor("Test").replace(p, new)
    assert word.visible(p) == new and word.visible(p, False) == old
    assert p[0] is head and word.zotero(p) == fields


@pytest.mark.parametrize(
    "changed",
    [
        "A new item",
        "a",
        "start\ta\nend",
        "",
        "prefix an old item",
        "an old item appended",
    ],
)
def test_exact_round_trip(changed):
    p = word.w("p")
    for part in ["an ", "o", "ld item"]:
        p.append(word.run(part))
    word.Editor("Test").replace(p, changed)
    assert word.visible(p) == changed and word.visible(p, False) == "an old item"


def test_split_at_manual_break():
    root = word.w("body")
    p = word.w("p")
    root.append(p)
    p.append(word.run("one\ntwo"))
    a = word.split_paragraph(p, 4)
    assert word.visible(a) == "two"
    assert word.visible(p) == "one\n"
