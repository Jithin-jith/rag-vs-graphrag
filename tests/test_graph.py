"""Tests for Neo4j graph builder and client interactions."""

import pytest
from unittest.mock import MagicMock, patch, call


class TestGraphBuilder:
    def test_insert_triples_skips_incomplete(self):
        mock_client = MagicMock()
        from src.graph.builder import insert_triples
        triples = [
            {"subject": "A", "predicate": "rel", "object": "B", "source": "s"},
            {"subject": "", "predicate": "rel", "object": "B", "source": "s"},  # invalid
            {"subject": "C", "predicate": "rel", "object": "", "source": "s"},  # invalid
        ]
        insert_triples(mock_client, triples)
        assert mock_client.run_write.call_count == 1

    def test_insert_triples_calls_upsert_for_each_valid(self, sample_triples):
        mock_client = MagicMock()
        from src.graph.builder import insert_triples
        insert_triples(mock_client, sample_triples)
        assert mock_client.run_write.call_count == len(sample_triples)

    def test_link_entities_to_chunks(self, sample_triples):
        mock_client = MagicMock()
        from src.graph.builder import link_entities_to_chunks
        link_entities_to_chunks(mock_client, sample_triples)
        # Each triple contributes 2 entities (subject + object)
        assert mock_client.run_write.call_count == len(sample_triples) * 2

    def test_setup_schema_creates_constraint_and_index(self):
        mock_client = MagicMock()
        from src.graph.builder import setup_schema
        setup_schema(mock_client)
        assert mock_client.run_write.call_count == 2


class TestNeo4jClient:
    def test_client_runs_query(self):
        with patch("src.graph.neo4j_client.GraphDatabase") as mock_gdb:
            mock_session = MagicMock()
            mock_record = MagicMock()
            mock_record.data.return_value = {"name": "Albert Einstein"}
            mock_session.run.return_value = [mock_record]
            mock_gdb.driver.return_value.session.return_value.__enter__ = lambda s: mock_session
            mock_gdb.driver.return_value.session.return_value.__exit__ = MagicMock(return_value=False)

            from src.graph.neo4j_client import Neo4jClient
            client = Neo4jClient(uri="bolt://localhost:7687", user="neo4j", password="test")
            result = client.run("MATCH (e:Entity) RETURN e.name AS name")

        assert result == [{"name": "Albert Einstein"}]
