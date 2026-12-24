"""Clean pages -> overlapping chunks that end at sentence boundaries.

Each chunk keeps its page numbers and section heading, so answers can cite them.
"""
import re

HEADING = re.compile(r"^\d{1,2}(\.\d{1,2}){1,2} [A-Z].{2,80}$")
END_MATTER = re.compile(r"^(What you have learnt|Exercises)$", re.I)
# Split after . ! ? when a new sentence starts, but not inside 'Fig. 11.2' or list numbers '1. Why'.
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!Fig\.)(?<!\s\d\.)\s+(?=[A-Z0-9(“])")

SKIP_SECTIONS = {"exercises"}  # questions without answers; see README
MIN_WORDS = 15


def split_sections(pages):
    """Return [(section title, [(line, page number), ...]), ...]."""
    sections = [("Introduction", [])]
    previous_was_heading = False
    for p in pages:
        for line in p["text"].split("\n"):
            if HEADING.match(line) or END_MATTER.match(line):
                sections.append((line, []))
                previous_was_heading = True
            elif previous_was_heading and line.isupper():
                title, body = sections[-1]
                sections[-1] = (f"{title} {line}", body)  # heading wrapped onto a second line
            else:
                sections[-1][1].append((line, p["page"]))
                previous_was_heading = False
    return sections


def tidy_title(title):
    """'11.3.1 ECHO' -> '11.3.1 Echo'"""
    number, _, words = title.partition(" ")
    return f"{number} {words.capitalize()}" if words.isupper() else title


def split_sentences(lines):
    """Join hard-wrapped lines, then split into [(sentence, page number), ...]."""
    text, starts = "", []  # starts[i] = (position in text, page) for each line
    for line, page in lines:
        if text and not text.endswith("-"):
            text += " "
        starts.append((len(text), page))
        text += line

    def page_at(position):
        return max((s for s in starts if s[0] <= position), key=lambda s: s[0])[1]

    out, begin = [], 0
    for m in SENTENCE_END.finditer(text):
        out.append((text[begin : m.start()], page_at(begin)))
        begin = m.end()
    if text[begin:].strip():
        out.append((text[begin:], page_at(begin)))
    return out


def count_words(sentences):
    return sum(len(s.split()) for s, _ in sentences)


def chunk_pages(pages, target_words=140, overlap_words=30):
    chunks = []

    def save(sentences, section):
        chunks.append(
            {
                "id": f"c{len(chunks):03d}",
                "text": " ".join(s for s, _ in sentences),
                "pages": sorted({page for _, page in sentences}),
                "section": tidy_title(section),
            }
        )

    for section, lines in split_sections(pages):
        if section.lower() in SKIP_SECTIONS:
            continue
        buffer, fresh = [], 0  # fresh = words not yet saved in any chunk
        for sentence, page in split_sentences(lines):
            words = sentence.split()
            # Tables and formulas have no full stops: cut very long 'sentences' by word count.
            for i in range(0, len(words), target_words):
                piece = words[i : i + target_words]
                buffer.append((" ".join(piece), page))
                fresh += len(piece)
                if count_words(buffer) >= target_words:
                    save(buffer, section)
                    tail = []
                    while buffer and count_words(tail) < overlap_words:
                        tail.insert(0, buffer.pop())
                    # one huge sentence is not an overlap, it would only repeat the chunk
                    buffer = tail if count_words(tail) < target_words / 2 else []
                    fresh = 0
        if fresh and count_words(buffer) >= MIN_WORDS:
            save(buffer, section)
    return chunks
