"""Layout model over the text layer: words -> visual rows -> labelled numeric cells with year columns.

Chunking destroys financial tables, so nothing is chunked. Every number keeps its row label, the column
header it sits under, the page unit and its exact bounding box.
"""
import re
from dataclasses import dataclass, field

from .textutil import YEAR_RE, normalise, parse_number

LABEL_GAP = 14.0          # horizontal gap that separates two independent text runs on one visual line
HEADER_LOOKBACK = 45      # rows searched above a cell for its column-year header
_MONTHS = ("january february march april may june july august september october november december jan feb mar apr "
           "jun jul aug sep sept oct nov dec").split()
_HEADERISH = set(_MONTHS) | set(
    "year years ended ending fiscal fy as of at for the in millions thousands billions december month months "
    "twelve three nine six quarter restated pro forma actual 31 30 29 28 change".split()
)
_UNIT_RE = re.compile(r"\b(?:in|\$ in|amounts in|dollars in)\s+(thousands|millions|billions)\b|\((thousands|millions|billions)\)|"
                      r"\$\s*(?:in\s+)?(millions|thousands|billions)", re.I)


@dataclass
class Cell:
    value: float
    text: str
    bbox: tuple
    is_pct: bool
    row: int
    label: str = ""
    year: int = None
    col: int = 0                 # position among the numeric cells of its run
    label_x0: float = None       # left edge of the label text, used to follow wrapped labels
    uid: str = ""


@dataclass
class Row:
    words: list
    y: float
    cells: list = field(default_factory=list)
    text: str = ""
    label: str = ""              # label of the first numeric run


def group_rows(words):
    rows = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc, h = (w[1] + w[3]) / 2, w[3] - w[1]
        if rows and abs(rows[-1][0] - yc) <= max(2.0, 0.42 * min(h, 14)):
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    return [Row(words=sorted(r, key=lambda w: w[0]), y=y) for y, r in rows]


def _is_filler(text):
    return text in ("$", "%", "(", ")", "—", "–", "-", "|", "*") or not text.strip(".·…_ ")


def _scan_row(row, row_index):
    """Split one visual row into (label, numeric cells) runs."""
    words = row.words
    label_words, cells = [], []
    last_x1, col, current, current_x0 = None, 0, "", None
    label_x0 = None
    for i, w in enumerate(words):
        x0, y0, x1, y1, text = w
        gap = (x0 - last_x1) if last_x1 is not None else 0.0
        last_x1 = x1
        if _is_filler(text):
            continue
        if text.startswith("$") and len(text) > 1 and parse_number(text) is None:
            continue
        parsed = parse_number(text)
        if parsed is not None:
            nxt = words[i + 1] if i + 1 < len(words) else None
            nxt_is_text = (nxt is not None and nxt[0] - x1 < 5.0 and re.search(r"[A-Za-z]{2}", nxt[4]) is not None)
            footnote = re.fullmatch(r"\(\d\)", text) is not None and label_words and gap < 8.0
            if footnote:
                continue
            plain = re.fullmatch(r"\d{1,4}", text) is not None      # "$97 million" in prose stays a value
            if nxt_is_text and plain and not cells:  # a number inside a label ("Level 3 balance")
                label_x0 = x0 if not label_words else label_x0
                label_words.append(text)
                continue
            if not cells:
                current = " ".join(label_words)
                current_x0 = label_x0 if label_words else None
                col = 0
            value, pct = parsed
            if i and re.fullmatch(r"\d{1,2},", text) and words[i - 1][4].lower().strip(".") in _MONTHS:
                label_words.append(text)             # the day in "December 31,"
                continue
            if nxt is not None and nxt[4] == "%":
                pct = True
            if text.startswith("(") and not text.endswith((")", ")%")) and nxt is not None and nxt[4].startswith(")"):
                value = -abs(value)
            cells.append(Cell(value=value, text=text, bbox=(x0, y0, x1, y1), is_pct=pct, row=row_index,
                              label=current, col=col, label_x0=current_x0))
            col += 1
            continue
        if cells and (gap > LABEL_GAP or re.search(r"[A-Za-z]{3}", text)):
            row.cells.extend(cells)
            cells, label_words = [], []
        elif not cells and label_words and gap > 1.3 * LABEL_GAP:
            label_words = []                         # unrelated text column to the left
        if not label_words:
            label_x0 = x0
        label_words.append(text)
    row.cells.extend(cells)
    row.text = " ".join(w[4] for w in words)
    row.label = row.cells[0].label if row.cells else " ".join(w[4] for w in words if not _is_filler(w[4]))


def _header_years(row):
    """Year tokens of a row that look like column headers rather than years mentioned in prose."""
    found = []
    words = row.words
    for i, w in enumerate(words):
        m = YEAR_RE.match(w[4])
        if not m:
            continue
        ok = True
        for j, side in ((i - 1, "left"), (i + 1, "right")):
            if 0 <= j < len(words):
                other = words[j]
                gap = w[0] - other[2] if side == "left" else other[0] - w[2]
                if gap < 6.0:
                    token = other[4].lower().strip(".,:;()$")
                    if token and not (token in _HEADERISH or YEAR_RE.match(other[4]) or token.isdigit()):
                        ok = False
        if ok:
            found.append((int(m.group(1)), (w[0] + w[2]) / 2, w[2]))
    return found


def assign_years(rows):
    headers = [_header_years(r) for r in rows]
    for idx, row in enumerate(rows):
        for cell in row.cells:
            if YEAR_RE.match(cell.text):
                continue
            cx = (cell.bbox[0] + cell.bbox[2]) / 2
            for j in range(idx - 1, max(-1, idx - HEADER_LOOKBACK), -1):
                if not headers[j]:
                    continue
                best = min(headers[j], key=lambda h: min(abs(h[1] - cx), abs(h[2] - cell.bbox[2])))
                dist = min(abs(best[1] - cx), abs(best[2] - cell.bbox[2]))
                if dist <= 34.0:
                    cell.year = best[0]
                    break


def page_unit(rows):
    for row in rows:
        m = _UNIT_RE.search(row.text)
        if m:
            return next(g for g in m.groups() if g).lower()
    return ""


@dataclass
class PageModel:
    doc_id: str
    page: int                    # 1-based
    rows: list
    unit: str = ""

    @property
    def cells(self):
        for row in self.rows:
            yield from row.cells


def build_page(doc_id, page_no, words):
    rows = group_rows(words)
    for i, row in enumerate(rows):
        _scan_row(row, i)
    assign_years(rows)
    return PageModel(doc_id=doc_id, page=page_no, rows=rows, unit=page_unit(rows))


def row_labels(page, row_index, cells=None):
    """Candidate labels for a labelled run: its own, then extended by the line(s) wrapped above it.

    Only text inside the label's own horizontal band is followed, so a neighbouring prose column on a
    two-column page cannot leak into the label.
    """
    row = page.rows[row_index]
    cells = cells or row.cells
    if not cells:
        return []
    first = cells[0]
    labels = [first.label]
    if first.label_x0 is not None:
        left, right = first.label_x0 - 20.0, first.bbox[0]
        prefix, last_y = first.label, row.y
        for j in range(row_index - 1, max(-1, row_index - 8), -1):
            above = page.rows[j]
            if last_y - above.y > 17.0 or len(labels) > 3:
                break
            band = [w for w in above.words if w[0] >= left and w[2] <= right]
            if not band:
                continue
            if any(c.bbox[0] >= first.bbox[0] - 5 for c in above.cells):
                break                                # reached the previous table row
            prefix = " ".join(w[4] for w in band if not _is_filler(w[4])) + " " + prefix
            labels.append(prefix)
            last_y = above.y
    return [normalise(x) for x in labels]
