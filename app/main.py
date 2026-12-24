"""FastAPI endpoints: checks input, calls the other modules, returns JSON or a clear error."""
import os
import tempfile
from functools import lru_cache
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from . import chunker, extract, images, llm, store, tutor
from . import config as C

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
IMAGES = images.load_images()


@lru_cache
def image_vectors():
    """Built on first use, so the server starts even if Ollama is not running yet."""
    return images.build_image_index(IMAGES)


@app.exception_handler(llm.ModelUnavailable)
def model_unavailable(_, error):
    return JSONResponse(status_code=503, content={"detail": str(error)})


def load_topic(topic_id: str):
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.get("/", include_in_schema=False)
def home():
    return FileResponse("static/index.html")


# Plain 'def', not 'async def': FastAPI then runs these in worker threads,
# so one slow model call does not freeze the server for everyone else.
@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    if (file.size or 0) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    data = file.file.read()
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    topic_id = store.make_topic_id(data)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "upload.pdf")
        with open(path, "wb") as f:
            f.write(data)
        try:
            pages = extract.extract_pages(path)
        except ValueError as e:
            raise HTTPException(422, str(e))

    topic = store.load(topic_id)
    if topic:  # same PDF uploaded before
        chunks = topic[0]
    else:
        chunks = chunker.chunk_pages(pages, C.CHUNK_WORDS, C.OVERLAP_WORDS)
        if not chunks:
            raise HTTPException(422, "No usable text found in this PDF")
        store.save(topic_id, chunks, llm.embed_documents([c["text"] for c in chunks]))
    return {"topicId": topic_id, "pages": len(pages), "chunks": len(chunks)}


class ChatIn(BaseModel):
    topicId: str
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)]


@app.post("/chat")
def chat(body: ChatIn):
    chunks, vectors = load_topic(body.topicId)
    result = tutor.ask(body.question, chunks, vectors, IMAGES, image_vectors())
    return {
        "answer": result["answer"],
        "image": result["image"],
        "sources": result["sources"],
        "debug": {
            "top_score": round(result["top_score"], 3),
            "grounded": result["grounded"],
            "llm_called": result["llm_called"],
        },
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    load_topic(topic_id)
    return IMAGES
