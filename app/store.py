"""Saves and loads one topic: data/<topicId>/chunks.json and data/<topicId>/vectors.npy"""
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

from . import config as C

_cache = {}


def make_topic_id(pdf_bytes: bytes) -> str:
    """Same PDF + same indexing settings => same id, so a repeated upload is not embedded twice."""
    settings = f"{C.EMBED_MODEL}|{C.FAKE_MODELS}|{C.CHUNK_WORDS}|{C.OVERLAP_WORDS}"
    return hashlib.sha256(settings.encode() + pdf_bytes).hexdigest()[:16]


def topic_dir(topic_id: str) -> str:
    # The id comes from the browser. Letters and digits only blocks paths like ../../etc
    if not (topic_id.isascii() and topic_id.isalnum()):
        raise ValueError("Invalid topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    final = topic_dir(topic_id)
    os.makedirs(C.DATA_DIR, exist_ok=True)
    # Write to a temporary folder first, so a crash never leaves a half-saved topic.
    tmp = tempfile.mkdtemp(dir=C.DATA_DIR, prefix="tmp")
    with open(os.path.join(tmp, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    np.save(os.path.join(tmp, "vectors.npy"), vectors)
    try:
        os.rename(tmp, final)
    except OSError:  # another upload of the same PDF finished first
        shutil.rmtree(tmp, ignore_errors=True)


def load(topic_id: str):
    """Return (chunks, vectors), or None if the topic does not exist."""
    if topic_id in _cache:
        return _cache[topic_id]
    folder = topic_dir(topic_id)
    if not os.path.isdir(folder):
        return None
    with open(os.path.join(folder, "chunks.json"), encoding="utf-8") as f:
        chunks = json.load(f)
    _cache[topic_id] = (chunks, np.load(os.path.join(folder, "vectors.npy")))
    return _cache[topic_id]
