"""Page text for the model, read column by column, with every table number tagged by an id.

Why this exists. pdfplumber's extract_text reads whole lines straight across the page, so two
columns, or two tables printed side by side, come out interleaved, and numbers end up filed under
the wrong table. Here each line is cut at its wide gaps. Pieces that sit wholly in the left or the
right half of the page are read as two columns (all of the left, then all of the right), and a line
that spans the middle is read in place. Side-by-side tables therefore come out one after the other.

Every number on a table-like line (a line with two or more numbers) is written as `79.5⟨12⟩`. The
model cites a table value by its id, and we know that id's exact position on the page, so the bbox
of a result is never a guess and a number that appears twice on a page is never confused.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pdfplumber

from kdb_tools.locate import find_quote, inside

NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
NUMERIC_WORD = re.compile(r"[(]?[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?:\s*[±]\s*\d+(?:\.\d+)?)?[)]?[*†‡§]*")
EMPTY_CELL = {"-", "–", "—", "−", "N/A", "n/a", "✗", "✓", "x"}


@dataclass
class Cell:
    """One tagged number: what the page prints, the number in it, and where that number is."""

    page: int
    id: int
    printed: str  # the whole word, such as (79.5) or 85.7±0.3
    value: str  # the number alone, such as 79.5: what a MediaRef cites
    bbox: list[float]  # of the number alone, in PDF points from the bottom left


@dataclass
class PageText:
    page: int
    text: str
    cells: dict[int, Cell]


def _lines(words: list[dict]) -> list[list[dict]]:
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["bottom"]), w["x0"])):
        if lines and abs(w["bottom"] - lines[-1][0]["bottom"]) <= 2.5:
            lines[-1].append(w)
        else:
            lines.append([w])
    for line in lines:
        line.sort(key=lambda w: w["x0"])
    return lines


def _segments(line: list[dict]) -> list[list[dict]]:
    """A line cut wherever the gap between two words is wider than two characters."""
    out, cur = [], [line[0]]
    for a, b in zip(line, line[1:]):
        size = max(a.get("size", 10), b.get("size", 10))
        if b["x0"] - a["x1"] > 2 * size:
            out.append(cur)
            cur = []
        cur.append(b)
    out.append(cur)
    return out


def _number_box(page, word: dict, value: str) -> list[float] | None:
    """The bbox of the number inside this word, as find_quote (and so okf-ground) sees it."""
    h = page.height
    box = [word["x0"], h - word["bottom"], word["x1"], h - word["top"]]
    for span in find_quote(page, value):
        if inside(span, box):
            return span
    return None


def read_page(page, number: int) -> PageText:
    words = page.extract_words(x_tolerance=1.5, y_tolerance=2, extra_attrs=["size"])
    if not words:
        return PageText(number, "", {})
    mid = page.width / 2
    cells: dict[int, Cell] = {}

    def render(seg: list[dict], tag: bool) -> str:
        parts = []
        for w in seg:
            text = w["text"]
            m = NUMBER.search(text) if tag and NUMERIC_WORD.fullmatch(text) else None
            if m:
                box = _number_box(page, w, m.group())
                if box is not None:
                    cid = len(cells) + 1
                    cells[cid] = Cell(number, cid, text, m.group(), box)
                    text = f"{text}⟨{cid}⟩"
            parts.append(text)
        return " ".join(parts)

    out: list[str] = []
    left: list[str] = []
    right: list[str] = []

    def flush():
        out.extend(left)
        out.extend(right)
        left.clear()
        right.clear()

    for line in _lines(words):
        segs = _segments(line)
        numeric = sum(1 for w in line if NUMERIC_WORD.fullmatch(w["text"]))
        tag = numeric >= 2 or (numeric >= 1 and len(segs) >= 3)
        sides = []
        for s in segs:
            x0, x1 = s[0]["x0"], s[-1]["x1"]
            sides.append("L" if x1 <= mid + 10 else "R" if x0 >= mid - 10 else "F")
        # A table row: a label on the left and only numbers on the right is one row, not two columns.
        if "L" in sides and "R" in sides and all(
                all(NUMERIC_WORD.fullmatch(w["text"]) or w["text"] in EMPTY_CELL for w in s)
                for s, side in zip(segs, sides) if side == "R"):
            sides = ["F"] * len(sides)
        if "F" in sides:
            flush()
            out.append(" | ".join(render(s, tag) for s in segs))
        else:
            ls = [render(s, tag) for s, side in zip(segs, sides) if side == "L"]
            rs = [render(s, tag) for s, side in zip(segs, sides) if side == "R"]
            if ls:
                left.append(" | ".join(ls))
            if rs:
                right.append(" | ".join(rs))
    flush()
    return PageText(number, "\n".join(out), cells)


def read_pdf(pdf) -> list[PageText]:
    with pdfplumber.open(pdf) as doc:
        return [read_page(p, i + 1) for i, p in enumerate(doc.pages)]


def paper_title(pdf) -> str:
    """The full title of a paper: the lines of largest type in the top half of page 1 that hold at least
    two words. Words are sized by their largest character, so a title in small caps reads whole, and a
    lone large letter (a logo or drop cap) is not taken for the title."""
    with pdfplumber.open(pdf) as doc:
        page = doc.pages[0]
        half = page.height / 2
        # upright only: the arXiv stamp runs sideways down the left margin in large type
        chars = [c for c in page.chars if c["top"] < half and c["text"].strip() and c.get("upright", True)]
        words = [w for w in page.extract_words(x_tolerance=2) if w["top"] < half and w.get("upright", True)]
    if not words:
        return ""
    for w in words:
        inside = [c["size"] for c in chars if w["x0"] - 0.5 <= c["x0"] and c["x1"] <= w["x1"] + 0.5
                  and w["top"] - 2 <= c["top"] <= w["bottom"]]
        w["size"] = max(inside, default=0)
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(w["top"] - lines[-1][0]["top"]) <= 3:
            lines[-1].append(w)
        else:
            lines.append([w])
    sized = [(max(w["size"] for w in ln), ln) for ln in lines]
    multi = [sz for sz, ln in sized if len(ln) >= 2]
    if not multi:
        return ""
    biggest = max(multi)
    title = [ln for sz, ln in sized if sz >= biggest - 0.6]
    text = " ".join(w["text"] for ln in title for w in sorted(ln, key=lambda w: w["x0"]))
    return re.sub(r"\s+", " ", text).strip()
