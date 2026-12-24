"""Shared by the scripts: index a PDF in memory, without the server."""
from app import chunker, extract, llm
from app import config as C


def index_pdf(path, chunk_words=C.CHUNK_WORDS, overlap_words=C.OVERLAP_WORDS):
    chunks = chunker.chunk_pages(extract.extract_pages(path), chunk_words, overlap_words)
    return chunks, llm.embed_documents([c["text"] for c in chunks])
