"""PDF -> clean text, page by page, in human reading order.

Problems in Sound.pdf that this file deals with:
  * two columns                      -> read left column, then right column
  * bold text printed several times  -> collapse repeated lines
  * running headers and footers      -> drop blocks that hold nothing else
  * full-width text under columns    -> treat it as a separator between bands
  * page 11 is a copy of page 10     -> keep the first copy only
"""
import re

import pymupdf

# Text that is page furniture wherever it appears.
NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|S?OUND|C ?hapter|Q|uestions?|[•\uf0b7])$", re.I)
PAGE_NUMBER = re.compile(r"^\d{1,3}$")
END_MATTER = re.compile(r"^(What you have learnt|Exercises)$", re.I)
MIN_CHARS = 200  # less text than this in the whole PDF means it is probably scanned


def clean_block(text: str) -> list[str]:
    """Return the useful lines of one text block."""
    lines = []
    for line in text.splitlines():
        line = re.sub(r"_{2,}", "", line)  # 'Activity _____11.1' -> 'Activity 11.1'
        line = re.sub(r"\s+", " ", line).strip()
        if line and not NOISE.match(line):
            lines.append(line)
    # A bare number is a page number only if the block has nothing else in it.
    # Dropping every bare number would delete speeds such as 'Air 346' from Table 11.1.
    if all(PAGE_NUMBER.match(line) for line in lines):
        return []
    if END_MATTER.match(" ".join(lines)):
        return [" ".join(lines)]
    return lines


def ordered_blocks(page) -> list[list[str]]:
    """Return cleaned blocks (lists of lines) in reading order."""
    middle = page.rect.width / 2

    def is_wide(x0, x1):
        return x0 < middle - 20 and x1 > middle + 20

    items = []  # (x0, y0, x1, lines)
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:  # 0 = text, 1 = image
            continue
        texts = ["".join(s["text"] for s in line["spans"]) for line in block["lines"]]
        x0, y0, x1, _ = block["bbox"]
        lines = clean_block("\n".join(texts))
        if not lines:
            continue
        if is_wide(x0, x1):
            # May be real full-width text, or a left and a right piece glued together.
            for line, text in zip(block["lines"], texts):
                kept = clean_block(text) or ([text.strip()] if text.strip().isdigit() else [])
                if kept:
                    items.append((line["bbox"][0], line["bbox"][1], line["bbox"][2], kept))
        else:
            items.append((x0, y0, x1, lines))

    items.sort(key=lambda it: (round(it[1]), it[0]))
    result, left, right = [], [], []

    def close_band():
        result.extend(left + right)
        left.clear()
        right.clear()

    for x0, _, x1, lines in items:
        if is_wide(x0, x1) or END_MATTER.match(lines[0]):
            close_band()
            result.append(lines)
        elif x0 < middle - 20:
            left.append(lines)
        else:
            right.append(lines)
    close_band()
    return result


def drop_repeats(lines: list[str]) -> list[str]:
    """Collapse overprinted bold text: 'Fig. 11.7:' five times becomes one."""
    out = []
    for line in lines:
        if out and line == out[-1]:
            continue
        if out and line.startswith(out[-1]) and out[-1].startswith("Fig"):
            out[-1] = line  # 'Fig. 11.7:' then 'Fig. 11.7: Low pitch...'
            continue
        out.append(line)
    return out


def extract_pages(pdf_path: str) -> list[dict]:
    """Return [{"page": 1, "text": "..."}, ...]. Raises ValueError if the PDF is unusable."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Could not open this PDF: {e}")

    pages, seen = [], set()
    with doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected.")
        for number, page in enumerate(doc, start=1):
            lines = [line for block in ordered_blocks(page) for line in block]
            text = "\n".join(drop_repeats(lines))
            if text and text not in seen:
                seen.add(text)
                pages.append({"page": number, "text": text})

    if sum(len(p["text"]) for p in pages) < MIN_CHARS:
        raise ValueError("No readable text found. This looks like a scanned PDF and OCR is not supported.")
    return pages
