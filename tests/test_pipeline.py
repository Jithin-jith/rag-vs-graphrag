"""End-to-end pipeline tests (mocked I/O)."""

import pytest
from unittest.mock import MagicMock, patch


class TestIndexingPipeline:
    def test_index_text_returns_stats(self):
        mock_client = MagicMock()
        with (
            patch("src.pipeline.indexing.builder.setup_schema"),
            patch("src.pipeline.indexing.extract_triples_from_chunks", return_value=[
                {"subject": "A", "predicate": "rel", "object": "B", "source": "s", "chunk_index": 0}
            ]),
            patch("src.pipeline.indexing.builder.insert_triples"),
            patch("src.pipeline.indexing.builder.insert_chunks"),
            patch("src.pipeline.indexing.builder.link_entities_to_chunks"),
        ):
            from src.pipeline.indexing import index_text
            stats = index_text("Albert Einstein was born in Germany.", client=mock_client)

        assert "chunks" in stats
        assert "triples" in stats
        assert stats["triples"] == 1

    def test_index_text_produces_at_least_one_chunk(self):
        mock_client = MagicMock()
        with (
            patch("src.pipeline.indexing.builder.setup_schema"),
            patch("src.pipeline.indexing.extract_triples_from_chunks", return_value=[]),
            patch("src.pipeline.indexing.builder.insert_triples"),
            patch("src.pipeline.indexing.builder.insert_chunks"),
            patch("src.pipeline.indexing.builder.link_entities_to_chunks"),
        ):
            from src.pipeline.indexing import index_text
            stats = index_text("Short text.", client=mock_client)

        assert stats["chunks"] >= 1


class TestQueryPipeline:
    def test_ask_returns_answer(self):
        mock_client = MagicMock()
        with (
            patch("src.pipeline.query.retrieve", return_value={
                "graph_context": "Einstein born in Germany.",
                "vector_chunks": [],
                "combined_context": "Einstein born in Germany.",
            }),
            patch("src.pipeline.query.generate_answer", return_value="Einstein was born in Germany."),
        ):
            from src.pipeline.query import ask
            result = ask("Where was Einstein born?", client=mock_client)

        assert result["answer"] == "Einstein was born in Germany."
        assert result["question"] == "Where was Einstein born?"
        assert "graph_context" in result

    def test_ask_passes_question_to_retriever(self):
        mock_client = MagicMock()
        with (
            patch("src.pipeline.query.retrieve", return_value={
                "graph_context": "",
                "vector_chunks": [],
                "combined_context": "",
            }) as mock_retrieve,
            patch("src.pipeline.query.generate_answer", return_value="Unknown."),
        ):
            from src.pipeline.query import ask
            ask("What is the capital of Rome?", client=mock_client)

        mock_retrieve.assert_called_once_with(mock_client, "What is the capital of Rome?")
