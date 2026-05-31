"""Split documents into overlapping chunks for embedding and extraction."""

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Naive character-level sliding-window chunker."""
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def chunk_documents(docs: list[dict]) -> list[dict]:
    """Chunk every {source, text} doc and return {source, chunk_index, text} records."""
    records = []
    for doc in docs:
        for idx, chunk in enumerate(chunk_text(doc["text"])):
            records.append({"source": doc["source"], "chunk_index": idx, "text": chunk})
    return records
