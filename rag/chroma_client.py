"""ChromaDB persistent client and collection factory."""

import chromadb
from pathlib import Path

_PERSIST_DIR = str(Path(__file__).resolve().parents[1] / "data" / "chroma_db")


def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=_PERSIST_DIR)


def get_collection(client: chromadb.PersistentClient, name: str = "rag_chunks"):
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )
