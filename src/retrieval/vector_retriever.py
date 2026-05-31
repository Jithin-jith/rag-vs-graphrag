"""
Vector retrieval: embed a query, then find the most similar Chunk nodes in Neo4j
using in-memory cosine similarity.
"""

import numpy as np
import ollama
from config.settings import OLLAMA_EMBEDDING_MODEL, VECTOR_TOP_K
from src.graph.neo4j_client import Neo4jClient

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


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom else 0.0


def retrieve_chunks(client: Neo4jClient, query: str, top_k: int = VECTOR_TOP_K) -> list[dict]:
    """Return the top_k most similar chunks to the query (in-memory cosine ranking)."""
    query_emb = _embed(query)
    rows = client.run(
        "MATCH (c:Chunk) WHERE c.embedding IS NOT NULL "
        "RETURN c.text AS text, c.embedding AS embedding, c.source AS source"
    )
    scored = [
        {"text": r["text"], "source": r["source"], "score": _cosine(query_emb, r["embedding"])}
        for r in rows
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
