"""
Graph retrieval: use an LLM to identify entities in the query, then traverse
the knowledge graph to collect their neighborhoods as structured context.
"""

import json
import ollama
from config.settings import OLLAMA_LLM_MODEL
from src.graph.neo4j_client import Neo4jClient
from src.graph import queries

# ── OpenAI (commented out) ────────────────────────────────────────────────────
# from openai import OpenAI
# from config.settings import OPENAI_API_KEY, OPENAI_LLM_MODEL
# _openai = OpenAI(api_key=OPENAI_API_KEY)

_ENTITY_EXTRACTION_PROMPT = """Extract the key named entities (people, places, organizations, concepts) from this question.
Return ONLY a JSON object with an "entities" array of strings.
Example: {{"entities": ["Albert Einstein", "Physics"]}}
Question: {question}"""


def _extract_entities_from_query(question: str) -> list[str]:
    resp = ollama.chat(
        model=OLLAMA_LLM_MODEL,
        messages=[{"role": "user", "content": _ENTITY_EXTRACTION_PROMPT.format(question=question)}],
        format="json",
        options={"temperature": 0},
    )
    # ── OpenAI equivalent (commented out) ─────────────────────────────────────
    # resp = _openai.chat.completions.create(
    #     model=OPENAI_LLM_MODEL,
    #     messages=[{"role": "user", "content": _ENTITY_EXTRACTION_PROMPT.format(question=question)}],
    #     temperature=0,
    # )
    # raw = resp.choices[0].message.content or "[]"

    raw = resp.message.content or "{}"
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        return data.get("entities", [])
    except json.JSONDecodeError:
        return []


def _flatten_neighborhood(record: dict) -> str:
    """Convert a neighborhood record into a readable text snippet."""
    lines = [f"Entity: {record['entity']}"]
    for rel in record.get("outgoing", []):
        if rel.get("object"):
            lines.append(f"  -{rel['predicate']}-> {rel['object']}")
    for rel in record.get("incoming", []):
        if rel.get("subject"):
            lines.append(f"  <-{rel['predicate']}- {rel['subject']}")
    return "\n".join(lines)


def retrieve_graph_context(client: Neo4jClient, question: str) -> str:
    """Return a text block describing the graph neighborhood of entities in the question."""
    entities = _extract_entities_from_query(question)
    if not entities:
        return ""

    context_parts = []
    for entity in entities:
        rows = client.run(queries.GET_ENTITY_NEIGHBORHOOD, {"entity_name": entity})
        if not rows:
            fuzzy = client.run(queries.SEARCH_ENTITIES_BY_NAME, {"query": entity, "limit": 3})
            for match in fuzzy:
                rows += client.run(queries.GET_ENTITY_NEIGHBORHOOD, {"entity_name": match["name"]})

        for row in rows:
            context_parts.append(_flatten_neighborhood(row))

    return "\n\n".join(context_parts)
