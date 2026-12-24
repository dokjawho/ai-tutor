"""Compare chunk sizes by how often the right passage is in the retrieved top K.

Run:  python -m scripts.chunk_experiment ../Sound.pdf
A hit means a retrieved chunk contains one of the 'evidence' phrases in tests/golden.json.
"""
import json
import sys

from app import rag
from app import config as C
from scripts.common import index_pdf


def is_hit(item, chunks, hits):
    return any(phrase in chunks[i]["text"] for i, _ in hits for phrase in item["evidence"])


def main(pdf):
    with open("tests/golden.json", encoding="utf-8") as f:
        golden = [g for g in json.load(f) if "evidence" in g]
    print("words  overlap  chunks  hit@1  hit@4  context words")
    for words, overlap in [(80, 15), (80, 30), (140, 0), (140, 30), (250, 30), (250, 50)]:
        chunks, vectors = index_pdf(pdf, words, overlap)
        hit1 = hit4 = context = 0
        missed = []
        for g in golden:
            hits = rag.retrieve(g["q"], chunks, vectors, k=C.TOP_K)
            hit1 += is_hit(g, chunks, hits[:1])
            found = is_hit(g, chunks, hits)
            hit4 += found
            if not found:
                missed.append(g["q"])
            context += sum(len(chunks[i]["text"].split()) for i, _ in hits)
        n = len(golden)
        print(f"{words:5}  {overlap:7}  {len(chunks):6}  {hit1:2}/{n}  {hit4:2}/{n}  {context / n:.0f}   missed: {missed}")


if __name__ == "__main__":
    main(sys.argv[1])
