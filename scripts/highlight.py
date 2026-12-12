#!/usr/bin/env python3
"""Draw the evidence boxes of predictions onto the cited filing pages and save them as PNG images.

  python scripts/highlight.py --preds preds.jsonl --data-dir data --out highlights --ids S3,S7
"""
import argparse
import json
from pathlib import Path

import pymupdf

MARGIN = 36.0


def render(pdf_path, page_no, boxes, zoom=2.0, crop=True):
    """PNG bytes of one page with the boxes drawn on it, optionally cropped to the boxes plus a margin."""
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_no - 1]
        for x0, y0, x1, y1 in boxes:
            rect = pymupdf.Rect(x0 - 1.5, y0 - 1.0, x1 + 1.5, y1 + 1.0)
            page.draw_rect(rect, color=(0.85, 0.1, 0.1), fill=(1, 0.9, 0.1), fill_opacity=0.35, width=1.2)
        clip = None
        if crop and boxes:
            top = min(b[1] for b in boxes) - 2 * MARGIN
            bottom = max(b[3] for b in boxes) + 2 * MARGIN
            clip = pymupdf.Rect(MARGIN, max(0, top), page.rect.width - MARGIN, min(page.rect.height, bottom))
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip).tobytes("png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--data-dir", required=True, help="folder holding corpus_index.jsonl and the PDFs")
    ap.add_argument("--out", default="highlights")
    ap.add_argument("--ids", help="comma-separated query ids (default: all answered questions)")
    ap.add_argument("--full-page", action="store_true", help="render whole pages instead of cropping")
    a = ap.parse_args()

    data = Path(a.data_dir)
    files = {}
    for line in (data / "corpus_index.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            files[d["doc_id"]] = data / d["file"]
    wanted = set(a.ids.split(",")) if a.ids else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for line in Path(a.preds).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        pred = json.loads(line)
        if pred["abstained"] or (wanted and pred["query_id"] not in wanted):
            continue
        pages = {}
        for ev in pred["evidence"]:
            pages.setdefault((ev["doc_id"], ev["page"]), []).append(ev["bbox"])
        for (doc_id, page_no), boxes in pages.items():
            png = render(files[doc_id], page_no, boxes, crop=not a.full_page)
            (out / f"{pred['query_id']}_{doc_id}_p{page_no}.png").write_bytes(png)
            written += 1
    print(f"wrote {written} images to {out}")


if __name__ == "__main__":
    main()
