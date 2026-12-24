"""Run the golden set through the whole pipeline. The server is not needed, Ollama is.

Run:  python -m scripts.eval ../Sound.pdf

Columns
  top    best chunk similarity
  gate   the question was answered or refused as expected
  words  the answer contains at least one expected word (in-scope questions only)
  image  the picked image is the expected one ('any' in golden.json = no single right choice)
"""
import json
import sys

import numpy as np

from app import images, tutor
from scripts.common import index_pdf


def check(g, chunks, vectors, items, image_vectors):
    r = tutor.ask(g["q"], chunks, vectors, items, image_vectors)
    image = r["image"]
    image_scores = images.score_images(g["q"], r["answer"], items, image_vectors)
    refusal_expected = g.get("expect_refusal", False)
    text = r["answer"].lower()
    return {
        "q": g["q"],
        "top": r["top_score"],
        "grounded": r["grounded"],
        "llm_called": r["llm_called"],
        "answer": r["answer"],
        "gate": r["grounded"] != refusal_expected,
        "words": None if refusal_expected else any(w.lower() in text for w in g["expect_words"]),
        "image": image["id"] if image else None,
        "image_ok": g["expect_image"] == "any" or (image["id"] if image else None) == g["expect_image"],
        "best_image": items[int(np.argmax(image_scores))]["id"],
        "best_image_score": float(image_scores.max()),
    }


def report(rows):
    mark = {True: "ok", False: "FAIL", None: "-"}
    print(f"{'question':58} top   result    LLM  gate  words image")
    for r in rows:
        print(
            f"{r['q'][:57]:58} {r['top']:.2f}  {'answered' if r['grounded'] else 'refused ':8}  "
            f"{'yes' if r['llm_called'] else 'no ':3}  {mark[r['gate']]:4}  {mark[r['words']]:4}  "
            f"{mark[r['image_ok']]:4} {r['image'] or 'none'} (best {r['best_image']} {r['best_image_score']:.2f})"
        )
    in_scope = [r for r in rows if r["words"] is not None]
    print(f"\nanswer/refuse decision  {sum(r['gate'] for r in rows)}/{len(rows)}")
    print(f"expected word in answer {sum(r['words'] for r in in_scope)}/{len(in_scope)}")
    print(f"image choice            {sum(r['image_ok'] for r in rows)}/{len(rows)}")


def main(pdf):
    chunks, vectors = index_pdf(pdf)
    items = images.load_images()
    image_vectors = images.build_image_index(items)
    with open("tests/golden.json", encoding="utf-8") as f:
        golden = json.load(f)
    report([check(g, chunks, vectors, items, image_vectors) for g in golden])


if __name__ == "__main__":
    main(sys.argv[1])
