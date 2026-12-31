"""Edit runs in an existing DOCX package. Refuse to rewrite protected fields."""

import argparse
import difflib
import re
from copy import deepcopy
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MAIN = "word/document.xml"
SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def w(name, **attrs):
    return ET.Element(W + name, {W + k: str(v) for k, v in attrs.items()})


def xml(x):
    return ET.tostring(x, encoding="UTF-8", xml_declaration=True, standalone=True)


def visible(element, accept=True):
    excluded = W + ("del" if accept else "ins")
    pieces = []
    for node in element.iter():
        if node.tag not in (W + "t", W + "delText", W + "br", W + "tab"):
            continue
        if any(p.tag == excluded for p in node.iterancestors()):
            continue
        pieces.append({W + "br": "\n", W + "tab": "\t"}.get(node.tag, node.text or ""))
    return "".join(pieces)


def run(text, properties=None, deleted=False):
    r = w("r")
    if properties is not None:
        r.append(deepcopy(properties))
    for t in re.split("([\t\n])", text):
        if not t:
            continue
        if t in ("\t", "\n"):
            r.append(w("tab" if t == "\t" else "br"))
            continue
        node = w("delText" if deleted else "t")
        node.text = t
        if t.strip() != t:
            node.set(SPACE, "preserve")
        r.append(node)
    return r


def spans(old, new, minimum=1):
    """Unchanged slices and changes, indexed by original character offsets."""

    def tokens(s):
        return re.findall(r"\w+|\s+|[^\w\s]", s)

    a, b = tokens(old), tokens(new)
    ai = bi = 0
    for i, j, n in difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).get_matching_blocks():
        equal = "".join(a[i : i + n])
        if n and len(equal) < minimum and i and j and i + n < len(a) and j + n < len(b):
            continue
        start = sum(map(len, a[:ai]))
        stop = sum(map(len, a[:i]))
        if start < stop or bi < j:
            yield start, stop, "".join(b[bi:j])
        if n:
            yield stop, stop + len(equal), None
        ai = i + n
        bi = j + n


def segments(p):
    """Keep complex fields and hyperlinks in place as immutable boundaries."""
    nodes = []
    field = []
    depth = 0
    for node in p:
        marks = [t.get(W + "fldCharType") for t in node.iter(W + "fldChar")]
        if depth or marks:
            depth += marks.count("begin") - marks.count("end")
            field.append(node)
            if depth == 0:
                yield nodes, field
                nodes = []
                field = []
        elif node.tag == W + "r":
            if visible(node):
                nodes.append(node)
        elif visible(node):
            yield nodes, [node]
            nodes = []
    if field or depth:
        raise ValueError("Field continues beyond this paragraph")
    yield nodes, []


class Package:
    def __init__(self, source):
        with ZipFile(source) as z:
            self.parts = {n: z.read(n) for n in z.namelist()}
        self.root = ET.fromstring(self.parts[MAIN])
        self.paragraphs = self.root.find(W + "body").findall(W + "p")

    def save(self, target):
        self.parts[MAIN] = xml(self.root)
        with ZipFile(target, "w", ZIP_DEFLATED) as z:
            for n, data in self.parts.items():
                z.writestr(n, data)


class Editor:
    def __init__(self, author=None, start=1):
        self.author = author
        self.ids = count(start)
        self.stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def mark(self, kind, child=None):
        if not self.author:
            return child
        rev = w(kind, id=next(self.ids), author=self.author, date=self.stamp)
        if child is not None:
            rev.append(child)
        return rev

    def para_mark(self, p, kind):
        if not self.author:
            return
        pp = p.find(W + "pPr")
        if pp is None:
            pp = w("pPr")
            p.insert(0, pp)
        rp = pp.find(W + "rPr")
        if rp is None:
            rp = w("rPr")
            pp.append(rp)
        rp.append(self.mark(kind))

    def insert_after(self, p, text, pp=None, rp=None):
        fresh = w("p")
        if pp is not None:
            fresh.append(deepcopy(pp))
        self.para_mark(fresh, "ins")
        fresh.append(self.mark("ins", run(text, rp)))
        p.addnext(fresh)
        return fresh

    def replace(self, p, text, properties=None, minimum=1):
        """Patch changed spans only. Preserve original runs between edits."""
        if any(True for k in ("ins", "del") for _ in p.iter(W + k)):
            raise ValueError("Pre-existing revisions")
        if visible(p) == text:
            return
        cursor = 0
        work = []
        for nodes, anchor in segments(p):
            if anchor:
                protected = "".join(map(visible, anchor))
                end = text.index(protected, cursor)
            else:
                end = len(text)
                protected = ""
            work.append((nodes, text[cursor:end], anchor))
            cursor = end + len(protected)
        for nodes, target, anchor in work:
            old = "".join(map(visible, nodes))
            if target == old:
                continue
            if not nodes:
                change = self.mark("ins", run(target, properties))
                if anchor:
                    anchor[0].addprevious(change)
                else:
                    p.append(change)
                continue
            index = []
            pos = 0
            for r in nodes:
                if any(
                    t.tag
                    not in {
                        W + k
                        for k in ["rPr", "t", "tab", "br", "lastRenderedPageBreak"]
                    }
                    for t in r
                ):
                    raise ValueError("Complex run")
                val = visible(r)
                index.append((r, val, pos, pos + len(val)))
                pos += len(val)
            untouched = set()
            for start, stop, replacement in spans(old, target, minimum):
                for r, val, lo, hi in index:
                    if hi <= start or lo >= stop:
                        continue
                    if replacement is None and lo >= start and hi <= stop:
                        untouched.add(r)
                        continue
                    sub = val[max(start - lo, 0) : min(hi, stop) - lo]
                    if replacement is None:
                        r.addprevious(run(sub, r.find(W + "rPr")))
                    elif self.author:
                        r.addprevious(
                            self.mark("del", run(sub, r.find(W + "rPr"), True))
                        )
                if replacement:
                    changed = self.mark("ins", run(replacement, properties))
                    after = next((r for r, _, _, hi in index if hi > stop), None)
                    if after is None:
                        index[-1][0].addnext(changed)
                    else:
                        after.addprevious(changed)
            for r in nodes:
                if r not in untouched:
                    p.remove(r)
        if visible(p) != text:
            raise ValueError("Edited text differs from requested text")


def zotero(root):
    fields = []
    buf = None
    for node in root.iter():
        if node.tag == W + "fldChar":
            kind = node.get(W + "fldCharType")
            if kind == "begin":
                buf = [kind]
            elif buf is not None:
                buf.append(kind)
                if kind == "end":
                    if "ZOTERO_" in "".join(buf):
                        fields.append(tuple(buf))
                    buf = None
        elif buf is not None and node.tag in [W + "instrText", W + "t"]:
            buf.append(node.text or "")
    if buf is not None:
        raise ValueError("Unclosed field")
    return fields


def compare(source, edited, redline):
    def body(doc, accept=True):
        return [s for p in doc.paragraphs if (s := visible(p, accept))]

    if not zotero(source.root) == zotero(edited.root) == zotero(redline.root):
        raise ValueError("Field mismatch")
    if body(source) != body(redline, False) or body(edited) != body(redline):
        raise ValueError("Revision mismatch")
    for name, data in edited.parts.items():
        if name.startswith("word/media/") and redline.parts.get(name) != data:
            raise ValueError("Media mismatch")


def replace_png(package, paragraph, image, alt, width_emu):
    """Replace only the related PNG and update extents in the existing drawing."""
    import posixpath

    from PIL import Image

    blips = paragraph.findall(".//{*}blip")
    if len(blips) != 1:
        raise ValueError("Expected one picture")
    rid = blips[0].get(
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
    )
    rels = ET.fromstring(package.parts["word/_rels/document.xml.rels"])
    target = next(r.get("Target") for r in rels if r.get("Id") == rid)
    key = posixpath.normpath(posixpath.join("word", target))
    if not key.endswith(".png") or key not in package.parts:
        raise ValueError("Expected existing PNG")
    with Image.open(image) as im:
        if im.format != "PNG":
            raise ValueError("Input must be PNG")
        height = round(width_emu * im.height / im.width)
    package.parts[key] = image.read_bytes()
    for t in paragraph.iter():
        name = ET.QName(t).localname
        if name in ("extent", "ext") and t.get("cx"):
            t.set("cx", str(width_emu))
            t.set("cy", str(height))
        if name == "srcRect":
            t.attrib.clear()
        if name in ("docPr", "cNvPr"):
            t.set("descr", alt)


def split_paragraph(p, offset):
    """Split a plain paragraph at a visible character boundary, moving intact runs."""
    if not 0 <= offset <= len(visible(p)):
        raise ValueError("Offset outside paragraph")
    if (
        any(t.tag not in (W + "pPr", W + "r", W + "proofErr") for t in p)
        or next(p.iter(W + "fldChar"), None) is not None
    ):
        raise ValueError("Complex paragraph")
    new = w("p")
    if p.find(W + "pPr") is not None:
        new.append(deepcopy(p.find(W + "pPr")))
    p.addnext(new)
    pos = 0
    for t in list(p):
        if t.tag == W + "pPr":
            continue
        text = visible(t)
        if pos >= offset:
            new.append(t)
        elif pos + len(text) > offset:
            if any(
                n.tag
                not in {
                    W + k for k in ["rPr", "t", "tab", "br", "lastRenderedPageBreak"]
                }
                for n in t
            ):
                raise ValueError("Complex split")
            fragment = offset - pos
            t.addprevious(run(text[:fragment], t.find(W + "rPr")))
            new.append(run(text[fragment:], t.find(W + "rPr")))
            p.remove(t)
        pos += len(text)
    return new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare nonempty paragraphs, Zotero fields and revised media"
    )
    for key in ("original", "edited", "redline"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    compare(*[Package(f) for f in (args.original, args.edited, args.redline)])
