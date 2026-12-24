"""Picks at most one diagram for an answer."""
import json
import os
import re

import numpy as np

from . import config as C
from . import llm

IMAGE_DIR = "static/images"
KEYWORD_BONUS = 0.08  # chosen with scripts.calibrate, see README


def load_images(path: str = "data/images.json") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    for item in items:
        if not os.path.exists(os.path.join(IMAGE_DIR, item["filename"])):
            raise FileNotFoundError(f"{item['filename']} is in {path} but not in {IMAGE_DIR}")
        item["url"] = f"/{IMAGE_DIR}/{item['filename']}"
    return items


def build_image_index(items: list[dict]) -> np.ndarray:
    texts = [f"{it['title']}. {', '.join(it['keywords'])}. {it['description']}" for it in items]
    return llm.embed_documents(texts)


def has_keyword(question: str, item: dict) -> bool:
    """Whole words only, so 'echo' does not match 'echocardiography'. A plural s is allowed."""
    return any(re.search(rf"\b{re.escape(k)}s?\b", question.lower()) for k in item["keywords"])


def score_images(question: str, answer: str | None, items: list[dict], vectors: np.ndarray) -> np.ndarray:
    """0.6 * similarity to question + 0.4 * similarity to answer + keyword bonus.

    Before the answer exists (answer=None) only the question is used.
    """
    q = llm.embed_queries([question] + ([answer[:500]] if answer else []))
    scores = vectors @ q[0]
    if answer:
        scores = 0.6 * scores + 0.4 * (vectors @ q[1])
    for i, item in enumerate(items):
        if has_keyword(question, item):
            scores[i] += KEYWORD_BONUS
    return scores


def pick_image(question, answer, items, vectors) -> dict | None:
    """Return the best image, or None when no image is a confident match."""
    scores = score_images(question, answer, items, vectors)
    best = int(np.argmax(scores))
    if scores[best] < C.IMG_MIN_SIM:  # a wrong picture is worse than no picture
        return None
    return {**items[best], "score": round(float(scores[best]), 3)}
