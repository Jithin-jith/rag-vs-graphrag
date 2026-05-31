"""Thin wrapper around the Neo4j driver for connection management."""

from neo4j import GraphDatabase, Driver
from config.settings import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD


class Neo4jClient:
    def __init__(
        self,
        uri: str = NEO4J_URI,
        user: str = NEO4J_USERNAME,
        password: str = NEO4J_PASSWORD,
    ):
        self._driver: Driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self._driver.close()

    def run(self, query: str, parameters: dict | None = None) -> list[dict]:
        with self._driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def run_write(self, query: str, parameters: dict | None = None) -> None:
        with self._driver.session() as session:
            session.execute_write(lambda tx: tx.run(query, parameters or {}))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
