"""Tests for vector, graph, and hybrid retrieval."""

import pytest
from unittest.mock import MagicMock, patch


class TestVectorRetriever:
    def test_retrieve_chunks_returns_top_k(self):
        mock_client = MagicMock()
        mock_client.run.return_value = [
            {"text": "Einstein studied Physics.", "embedding": [0.1, 0.9], "source": "doc1"},
            {"text": "Rome fell in 476 AD.", "embedding": [0.8, 0.2], "source": "doc2"},
            {"text": "The Nobel Prize was awarded.", "embedding": [0.15, 0.85], "source": "doc3"},
        ]
        with patch("src.retrieval.vector_retriever._embed", return_value=[0.1, 0.9]):
            from src.retrieval.vector_retriever import retrieve_chunks
            result = retrieve_chunks(mock_client, "What did Einstein study?", top_k=2)

        assert len(result) == 2
        assert result[0]["score"] >= result[1]["score"]

    def test_retrieve_chunks_empty_db(self):
        mock_client = MagicMock()
        mock_client.run.return_value = []
        with patch("src.retrieval.vector_retriever._embed", return_value=[0.5, 0.5]):
            from src.retrieval.vector_retriever import retrieve_chunks
            result = retrieve_chunks(mock_client, "Any question", top_k=5)
        assert result == []


class TestGraphRetriever:
    def test_retrieve_graph_context_calls_neighborhood(self):
        mock_client = MagicMock()
        mock_client.run.return_value = [
            {
                "entity": "Albert Einstein",
                "outgoing": [{"predicate": "born_in", "object": "Germany"}],
                "incoming": [],
            }
        ]
        with patch("src.retrieval.graph_retriever._extract_entities_from_query", return_value=["Albert Einstein"]):
            from src.retrieval.graph_retriever import retrieve_graph_context
            result = retrieve_graph_context(mock_client, "Where was Einstein born?")

        assert "Albert Einstein" in result
        assert "born_in" in result
        assert "Germany" in result

    def test_retrieve_graph_context_no_entities(self):
        mock_client = MagicMock()
        with patch("src.retrieval.graph_retriever._extract_entities_from_query", return_value=[]):
            from src.retrieval.graph_retriever import retrieve_graph_context
            result = retrieve_graph_context(mock_client, "???")
        assert result == ""


class TestHybridRetriever:
    def test_retrieve_combines_both_sources(self):
        mock_client = MagicMock()
        with (
            patch("src.retrieval.hybrid_retriever.retrieve_graph_context", return_value="Graph facts here"),
            patch("src.retrieval.hybrid_retriever.retrieve_chunks", return_value=[
                {"text": "Chunk text", "source": "doc1", "score": 0.9}
            ]),
        ):
            from src.retrieval.hybrid_retriever import retrieve
            result = retrieve(mock_client, "Test question")

        assert "Graph facts here" in result["combined_context"]
        assert "Chunk text" in result["combined_context"]
        assert len(result["vector_chunks"]) == 1

    def test_retrieve_handles_empty_graph_context(self):
        mock_client = MagicMock()
        with (
            patch("src.retrieval.hybrid_retriever.retrieve_graph_context", return_value=""),
            patch("src.retrieval.hybrid_retriever.retrieve_chunks", return_value=[
                {"text": "Only vector", "source": "doc1", "score": 0.8}
            ]),
        ):
            from src.retrieval.hybrid_retriever import retrieve
            result = retrieve(mock_client, "Test question")

        assert "Knowledge Graph Facts" not in result["combined_context"]
        assert "Only vector" in result["combined_context"]
