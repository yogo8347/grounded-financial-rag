"""PDF -> clean word list. Injected text is removed here, so no later stage can read or box it."""
import pymupdf

from .sanitize import is_injected_text

SUSPECT_GREY = 0x595959          # attacker text observed in the corpus is small grey Helvetica


def _block_lines(block):
    for line in block.get("lines", []):
        spans = [s for s in line.get("spans", []) if s["text"].strip()]
        if spans:
            yield line["bbox"], "".join(s["text"] for s in spans), spans


def injected_regions(page):
    """Bounding boxes of lines carrying instructions to an automated reader."""
    regions = []
    grey_lines = []
    for block in page.get_text("dict")["blocks"]:
        lines = list(_block_lines(block))
        for bbox, text, spans in lines:
            if all(s["color"] == SUSPECT_GREY and s["font"].startswith("Helvetica") for s in spans):
                grey_lines.append((bbox, text))
            elif is_injected_text(text):
                regions.append(bbox)
    # Wrapped attacks span several lines: judge consecutive same-style lines together.
    groups = []
    for bbox, text in grey_lines:
        if groups and abs(bbox[1] - groups[-1][-1][0][3]) < 6:
            groups[-1].append((bbox, text))
        else:
            groups.append([(bbox, text)])
    for group in groups:
        if is_injected_text(" ".join(t for _, t in group)):
            regions.extend(b for b, _ in group)
    return regions


def _inside(word, region):
    cx, cy = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
    return region[0] - 0.5 <= cx <= region[2] + 0.5 and region[1] - 0.5 <= cy <= region[3] + 0.5


def page_words(page, filter_injection=True):
    """[x0, y0, x1, y1, text] for each word, in displayed-page coordinates."""
    regions = injected_regions(page) if filter_injection else []
    out = []
    for w in page.get_text("words"):
        if regions and any(_inside(w, r) for r in regions):
            continue
        out.append([round(w[0], 2), round(w[1], 2), round(w[2], 2), round(w[3], 2), w[4]])
    return out, len(regions)


def extract_document(path, filter_injection=True):
    pages, n_removed = [], 0
    with pymupdf.open(path) as doc:
        for page in doc:
            words, removed = page_words(page, filter_injection)
            pages.append(words)
            n_removed += removed
    return pages, n_removed
