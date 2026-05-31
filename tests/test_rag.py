"""Tests for the standard ChromaDB RAG module."""

import pytest
from unittest.mock import MagicMock, patch


class TestRagIndexer:
    def test_index_text_upserts_to_collection(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        with patch("rag.indexer._embed", return_value=[[0.1] * 10]):
            from rag.indexer import index_text
            result = index_text("Albert Einstein was born in Germany.", mock_collection, source="test")

        assert result["chunks"] >= 1
        mock_collection.upsert.assert_called_once()

    def test_index_text_empty_string_returns_zero(self):
        mock_collection = MagicMock()
        with patch("rag.indexer._embed", return_value=[]):
            from rag.indexer import index_text
            result = index_text("", mock_collection)
        assert result["chunks"] == 0
        mock_collection.upsert.assert_not_called()


class TestRagRetriever:
    def _mock_chroma_query(self, mock_collection, docs, metadatas, distances):
        mock_collection.count.return_value = len(docs)
        mock_collection.query.return_value = {
            "documents": [docs],
            "metadatas": [metadatas],
            "distances": [distances],
        }

    def test_retrieve_returns_chunks_sorted_by_score(self):
        mock_collection = MagicMock()
        self._mock_chroma_query(
            mock_collection,
            docs=["Einstein studied Physics.", "Rome fell in 476 AD."],
            metadatas=[{"source": "doc1"}, {"source": "doc2"}],
            distances=[0.1, 0.5],
        )
        with patch("rag.retriever._embed", return_value=[0.1] * 10):
            from rag.retriever import retrieve
            result = retrieve("Einstein", mock_collection, top_k=2)

        assert len(result) == 2
        assert result[0]["score"] > result[1]["score"]
        assert result[0]["source"] == "doc1"

    def test_answer_calls_openai(self):
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "Einstein was born in Germany."
        with patch("rag.retriever._openai") as mock_openai:
            mock_openai.chat.completions.create.return_value = mock_resp
            from rag.retriever import answer
            result = answer("Where was Einstein born?", [{"text": "Einstein was born in Germany.", "source": "doc1"}])

        assert "Germany" in result
        mock_openai.chat.completions.create.assert_called_once()

    def test_retrieve_empty_collection_returns_empty(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_collection.query.return_value = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        with patch("rag.retriever._embed", return_value=[0.1] * 10):
            from rag.retriever import retrieve
            result = retrieve("question", mock_collection, top_k=5)
        assert result == []
