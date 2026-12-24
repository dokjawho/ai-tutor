"""The full question flow, shared by the API and the evaluation script."""
from . import images, rag

ENGLISH_ONLY = "I can only answer questions in English for now."


def is_english(text: str) -> bool:
    """False when most letters are from another script, such as Hindi or Kannada."""
    letters = [ch for ch in text if ch.isalpha()]
    return not letters or sum(ch.isascii() for ch in letters) / len(letters) > 0.5


def ask(question, chunks, vectors, items, image_vectors) -> dict:
    if not is_english(question):  # the embedding model is English-only
        return {
            "answer": ENGLISH_ONLY, "grounded": False, "image": None,
            "sources": [], "top_score": 0.0, "llm_called": False,
        }
    # 1. A diagram that matches the question adds its caption to the context.
    diagram = images.pick_image(question, None, items, image_vectors)
    # 2. Retrieve, then answer or refuse.
    result = rag.answer(question, chunks, vectors, diagram)
    # 3. Final image choice uses question + answer. A refusal never gets a picture.
    result["image"] = None
    if result["grounded"]:
        result["image"] = images.pick_image(question, result["answer"], items, image_vectors)
    return result
