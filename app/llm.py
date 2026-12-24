"""The only file that talks to a model. To swap Ollama for another provider, change this file.

FAKE_MODELS=1 replaces both models with a crude offline stand-in, for testing the API and UI.
"""
import hashlib
import re

import httpx
import numpy as np

from . import config as C

BATCH = 16  # texts per embedding request
FAKE_DIM = 256


class ModelUnavailable(Exception):
    """Ollama is not running, timed out, or does not have the model."""


def _post(path: str, body: dict, timeout: int) -> dict:
    try:
        r = httpx.post(f"{C.OLLAMA_URL}{path}", json=body, timeout=timeout)
    except httpx.TimeoutException:
        raise ModelUnavailable("Ollama took too long to reply. Please try again.")
    except httpx.TransportError:
        raise ModelUnavailable("Cannot reach Ollama. Start the Ollama app or run 'ollama serve'.")
    if r.status_code == 404:
        raise ModelUnavailable(f"Model not found. Run: ollama pull {body['model']}")
    if r.status_code != 200:
        raise ModelUnavailable(f"Ollama returned an error (status {r.status_code}).")
    return r.json()


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(FAKE_DIM, dtype="float32")
    for word in re.findall(r"[a-z]{4,}", text.lower()):
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % FAKE_DIM] += 1.0
    return v


def _embed(texts: list[str]) -> np.ndarray:
    """Return a float32 matrix with one unit-length row per text."""
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        rows = []
        for i in range(0, len(texts), BATCH):
            body = {"model": C.EMBED_MODEL, "input": texts[i : i + BATCH]}
            rows.extend(_post("/api/embed", body, timeout=120)["embeddings"])
        m = np.array(rows, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms  # unit length, so a dot product is the cosine similarity


# nomic-embed-text was trained with these prefixes. Keeping them here means no caller can forget one.
def embed_documents(texts: list[str]) -> np.ndarray:
    return _embed(["search_document: " + t for t in texts])


def embed_queries(texts: list[str]) -> np.ndarray:
    return _embed(["search_query: " + t for t in texts])


def chat(system: str, user: str) -> str:
    if C.FAKE_MODELS:
        return "[fake answer] " + user[-200:]
    body = {
        "model": C.CHAT_MODEL,
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 4096},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    return _post("/api/chat", body, timeout=180)["message"]["content"].strip()
