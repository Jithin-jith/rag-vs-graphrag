"""Embed and store document chunks in ChromaDB."""

import hashlib
import ollama
from config.settings import OLLAMA_EMBEDDING_MODEL
from src.ingestion.loader import load_plain_text, load_directory
from src.ingestion.chunker import chunk_documents

# ── OpenAI (commented out) ────────────────────────────────────────────────────
# from openai import OpenAI
# from config.settings import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL
# _openai = OpenAI(api_key=OPENAI_API_KEY)


def _embed(texts: list[str]) -> list[list[float]]:
    response = ollama.embed(model=OLLAMA_EMBEDDING_MODEL, input=texts)
    return response.embeddings
    # ── OpenAI equivalent (commented out) ─────────────────────────────────────
    # resp = _openai.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=texts)
    # return [item.embedding for item in resp.data]


def _chunk_id(source: str, chunk_index: int) -> str:
    return hashlib.md5(f"{source}:{chunk_index}".encode()).hexdigest()


def index_text(text: str, collection, source: str = "inline") -> dict:
    docs = load_plain_text(text, source)
    return _ingest(docs, collection)


def index_directory(directory: str, collection) -> dict:
    docs = load_directory(directory)
    return _ingest(docs, collection)


def _ingest(docs: list[dict], collection) -> dict:
    chunks = chunk_documents(docs)
    if not chunks:
        return {"chunks": 0}

    texts = [c["text"] for c in chunks]
    embeddings = _embed(texts)
    ids = [_chunk_id(c["source"], c["chunk_index"]) for c in chunks]
    metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]

    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    return {"chunks": len(chunks)}
