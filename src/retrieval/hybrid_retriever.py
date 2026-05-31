"""
Hybrid retrieval: combine graph context (structured) with vector chunks (unstructured).
This is the core GraphRAG retrieval strategy from the course.
"""

from src.graph.neo4j_client import Neo4jClient
from src.retrieval.graph_retriever import retrieve_graph_context
from src.retrieval.vector_retriever import retrieve_chunks
from config.settings import VECTOR_TOP_K


def retrieve(client: Neo4jClient, question: str, top_k: int = VECTOR_TOP_K) -> dict:
    """
    Returns:
        {
            "graph_context": str,        # structured facts from KG traversal
            "vector_chunks": list[dict], # top-k similar text chunks
            "combined_context": str,     # merged string ready for LLM prompt
        }
    """
    graph_ctx = retrieve_graph_context(client, question)
    chunks = retrieve_chunks(client, question, top_k=top_k)

    vector_ctx = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )

    sections = []
    if graph_ctx:
        sections.append(f"## Knowledge Graph Facts\n{graph_ctx}")
    if vector_ctx:
        sections.append(f"## Relevant Document Passages\n{vector_ctx}")

    return {
        "graph_context": graph_ctx,
        "vector_chunks": chunks,
        "combined_context": "\n\n".join(sections),
    }
