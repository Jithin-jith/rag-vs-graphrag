"""Cypher query templates used across the project."""

# ── Constraints & indexes ─────────────────────────────────────────────────────

CREATE_ENTITY_CONSTRAINT = """
CREATE CONSTRAINT entity_name IF NOT EXISTS
FOR (e:Entity) REQUIRE e.name IS UNIQUE
"""

CREATE_CHUNK_INDEX = """
CREATE INDEX chunk_source IF NOT EXISTS
FOR (c:Chunk) ON (c.source)
"""

# ── Write ──────────────────────────────────────────────────────────────────────

UPSERT_TRIPLE = """
MERGE (s:Entity {name: $subject})
MERGE (o:Entity {name: $object})
MERGE (s)-[r:RELATION {type: $predicate}]->(o)
ON CREATE SET r.source = $source, r.created_at = timestamp()
"""

UPSERT_CHUNK = """
MERGE (c:Chunk {source: $source, chunk_index: $chunk_index})
SET c.text = $text, c.embedding = $embedding
"""

LINK_ENTITY_TO_CHUNK = """
MATCH (e:Entity {name: $entity_name})
MATCH (c:Chunk {source: $source, chunk_index: $chunk_index})
MERGE (e)-[:MENTIONED_IN]->(c)
"""

# ── Read ───────────────────────────────────────────────────────────────────────

GET_ENTITY_NEIGHBORHOOD = """
MATCH (e:Entity {name: $entity_name})
OPTIONAL MATCH (e)-[r:RELATION]->(neighbor:Entity)
OPTIONAL MATCH (other:Entity)-[r2:RELATION]->(e)
RETURN
  e.name AS entity,
  collect(DISTINCT {predicate: r.type,  object: neighbor.name}) AS outgoing,
  collect(DISTINCT {predicate: r2.type, subject: other.name})   AS incoming
"""

SEARCH_ENTITIES_BY_NAME = """
MATCH (e:Entity)
WHERE toLower(e.name) CONTAINS toLower($query)
RETURN e.name AS name
LIMIT $limit
"""

GET_PATHS_BETWEEN = """
MATCH path = shortestPath((a:Entity {name: $start})-[*1..{max_hops}]-(b:Entity {{name: $end}}))
RETURN [n IN nodes(path) | n.name] AS nodes,
       [r IN relationships(path) | type(r)] AS rels
""".replace(
    "{max_hops}", "4"
)
