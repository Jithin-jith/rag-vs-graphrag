"""Tests for triple extraction logic."""

import pytest
from unittest.mock import patch, MagicMock


class TestTripleExtractor:
    def test_extract_triples_returns_list(self, sample_text):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = (
            '{"triples": ['
            '{"subject": "Albert Einstein", "predicate": "born_in", "object": "Germany"},'
            '{"subject": "Albert Einstein", "predicate": "won", "object": "Nobel Prize in Physics"}'
            ']}'
        )
        with patch("src.extraction.triple_extractor._client") as mock_client:
            mock_client.chat.completions.create.return_value = mock_response
            from src.extraction.triple_extractor import extract_triples
            result = extract_triples(sample_text)

        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0]["subject"] == "Albert Einstein"
        assert result[0]["predicate"] == "born_in"
        assert result[0]["object"] == "Germany"

    def test_extract_triples_handles_empty_response(self):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "[]"
        with patch("src.extraction.triple_extractor._client") as mock_client:
            mock_client.chat.completions.create.return_value = mock_response
            from src.extraction.triple_extractor import extract_triples
            result = extract_triples("Some unrelated text with no clear entities.")

        assert result == []

    def test_extract_triples_from_chunks_attaches_metadata(self, sample_chunks):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = (
            '[{"subject": "Einstein", "predicate": "born_in", "object": "Germany"}]'
        )
        with patch("src.extraction.triple_extractor._client") as mock_client:
            mock_client.chat.completions.create.return_value = mock_response
            from src.extraction.triple_extractor import extract_triples_from_chunks
            result = extract_triples_from_chunks(sample_chunks)

        assert len(result) == 1
        assert result[0]["source"] == "test"
        assert result[0]["chunk_index"] == 0

    def test_extract_handles_malformed_json(self):
        mock_response = MagicMock()
        mock_response.choices[0].message.content = "{}"
        with patch("src.extraction.triple_extractor._client") as mock_client:
            mock_client.chat.completions.create.return_value = mock_response
            from src.extraction.triple_extractor import extract_triples
            result = extract_triples("Some text.")

        assert result == []
