"""
Query pipeline:
  Question → Hybrid Retrieval (Graph + Vector) → LLM → Answer

This is the GraphRAG inference path.
"""

from src.graph.neo4j_client import Neo4jClient
from src.retrieval.hybrid_retriever import retrieve
from src.generation.answer_chain import generate_answer


def ask(question: str, client: Neo4jClient | None = None) -> dict:
    """
    Ask a question against the knowledge graph.

    Returns:
        {
            "question": str,
            "answer": str,
            "graph_context": str,
            "vector_chunks": list[dict],
        }
    """
    _client = client or Neo4jClient()
    try:
        retrieval = retrieve(_client, question)
        answer = generate_answer(question, retrieval["combined_context"])
        return {
            "question": question,
            "answer": answer,
            "graph_context": retrieval["graph_context"],
            "vector_chunks": retrieval["vector_chunks"],
        }
    finally:
        if client is None:
            _client.close()
