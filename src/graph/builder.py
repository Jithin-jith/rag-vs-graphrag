"""
Populate Neo4j with triples extracted from documents.
Also stores raw chunks with their embeddings for vector search.
"""

import ollama
from config.settings import OLLAMA_EMBEDDING_MODEL
from src.graph.neo4j_client import Neo4jClient
from src.graph import queries

# ── OpenAI (commented out) ────────────────────────────────────────────────────
# from openai import OpenAI
# from config.settings import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL
# _openai = OpenAI(api_key=OPENAI_API_KEY)


def _embed(text: str) -> list[float]:
    response = ollama.embed(model=OLLAMA_EMBEDDING_MODEL, input=text)
    return response.embeddings[0]
    # ── OpenAI equivalent (commented out) ─────────────────────────────────────
    # resp = _openai.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=text)
    # return resp.data[0].embedding


def setup_schema(client: Neo4jClient) -> None:
    client.run_write(queries.CREATE_ENTITY_CONSTRAINT)
    client.run_write(queries.CREATE_CHUNK_INDEX)


def insert_triples(client: Neo4jClient, triples: list[dict]) -> None:
    for t in triples:
        if not (t.get("subject") and t.get("predicate") and t.get("object")):
            continue
        client.run_write(
            queries.UPSERT_TRIPLE,
            {
                "subject": t["subject"],
                "predicate": t["predicate"],
                "object": t["object"],
                "source": t.get("source", ""),
            },
        )


def insert_chunks(client: Neo4jClient, chunks: list[dict]) -> None:
    for chunk in chunks:
        embedding = _embed(chunk["text"])
        client.run_write(
            queries.UPSERT_CHUNK,
            {
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "text": chunk["text"],
                "embedding": embedding,
            },
        )


def link_entities_to_chunks(client: Neo4jClient, triples: list[dict]) -> None:
    """Create MENTIONED_IN edges between entities and the chunk they came from."""
    for t in triples:
        for entity in (t.get("subject"), t.get("object")):
            if entity:
                client.run_write(
                    queries.LINK_ENTITY_TO_CHUNK,
                    {
                        "entity_name": entity,
                        "source": t.get("source", ""),
                        "chunk_index": t.get("chunk_index", 0),
                    },
                )
