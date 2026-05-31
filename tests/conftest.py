"""Shared pytest fixtures."""

import pytest


@pytest.fixture
def sample_text():
    return (
        "Albert Einstein was born in Germany in 1879. "
        "He studied Physics at ETH Zurich. "
        "Einstein won the Nobel Prize in Physics in 1921. "
        "He developed the theory of relativity."
    )


@pytest.fixture
def sample_chunks(sample_text):
    return [{"source": "test", "chunk_index": 0, "text": sample_text}]


@pytest.fixture
def sample_triples():
    return [
        {"subject": "Albert Einstein", "predicate": "born_in", "object": "Germany", "source": "test", "chunk_index": 0},
        {"subject": "Albert Einstein", "predicate": "studied_at", "object": "ETH Zurich", "source": "test", "chunk_index": 0},
        {"subject": "Albert Einstein", "predicate": "won", "object": "Nobel Prize in Physics", "source": "test", "chunk_index": 0},
    ]
