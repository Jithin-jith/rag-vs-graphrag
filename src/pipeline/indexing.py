"""
Indexing pipeline:
  Documents → Chunks → Triples → Neo4j Knowledge Graph + Vector Chunks

Run once (or incrementally) to populate the graph before querying.
"""

from src.ingestion.loader import load_directory, load_plain_text
from src.ingestion.chunker import chunk_documents
from src.extraction.triple_extractor import extract_triples_from_chunks
from src.graph.neo4j_client import Neo4jClient
from src.graph import builder


def index_directory(data_dir: str, client: Neo4jClient | None = None) -> dict:
    """Ingest all .txt files in data_dir into the knowledge graph."""
    _client = client or Neo4jClient()
    try:
        return _run_pipeline(load_directory(data_dir), _client)
    finally:
        if client is None:
            _client.close()


def index_text(text: str, source: str = "inline", client: Neo4jClient | None = None) -> dict:
    """Ingest a raw text string directly."""
    _client = client or Neo4jClient()
    try:
        return _run_pipeline(load_plain_text(text, source), _client)
    finally:
        if client is None:
            _client.close()


def _run_pipeline(docs: list[dict], client: Neo4jClient) -> dict:
    print(f"[indexing] {len(docs)} document(s) loaded.")

    builder.setup_schema(client)

    chunks = chunk_documents(docs)
    print(f"[indexing] {len(chunks)} chunk(s) created.")

    triples = extract_triples_from_chunks(chunks)
    print(f"[indexing] {len(triples)} triple(s) extracted.")

    builder.insert_triples(client, triples)
    builder.insert_chunks(client, chunks)
    builder.link_entities_to_chunks(client, triples)

    print("[indexing] Knowledge graph populated successfully.")
    return {"chunks": len(chunks), "triples": len(triples)}
