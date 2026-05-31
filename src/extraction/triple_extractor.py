"""
Use an LLM to extract (subject, predicate, object) triples from text chunks.
Each triple maps to one edge in the knowledge graph.
"""

import json
import ollama
from config.settings import OLLAMA_LLM_MODEL

# ── OpenAI (commented out) ────────────────────────────────────────────────────
# from openai import OpenAI
# from config.settings import OPENAI_API_KEY, OPENAI_LLM_MODEL
# _client = OpenAI(api_key=OPENAI_API_KEY)

_SYSTEM_PROMPT = """You are a knowledge graph extraction assistant.
Given a passage of text, extract factual triples in the form:
  {"subject": "...", "predicate": "...", "object": "..."}

Rules:
- subject and object are named entities (people, places, organizations, concepts).
- predicate is a concise verb phrase (e.g. "born_in", "studied", "won", "part_of").
- Use snake_case for predicates.
- Return ONLY a valid JSON object with a "triples" array. No explanation.
- Example: {"triples": [{"subject": "Albert Einstein", "predicate": "born_in", "object": "Germany"}]}
- If no factual triples can be extracted, return {"triples": []}.
"""


def extract_triples(text: str) -> list[dict]:
    """Return a list of {subject, predicate, object} dicts extracted from text."""
    response = ollama.chat(
        model=OLLAMA_LLM_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Text:\n{text}"},
        ],
        format="json",
        options={"temperature": 0},
    )
    # ── OpenAI equivalent (commented out) ─────────────────────────────────────
    # response = _client.chat.completions.create(
    #     model=OPENAI_LLM_MODEL,
    #     messages=[
    #         {"role": "system", "content": _SYSTEM_PROMPT},
    #         {"role": "user", "content": f"Text:\n{text}"},
    #     ],
    #     temperature=0,
    #     response_format={"type": "json_object"},
    # )
    # raw = response.choices[0].message.content or "{}"

    raw = response.message.content or "{}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return data
    return data.get("triples", [])


def extract_triples_from_chunks(chunks: list[dict]) -> list[dict]:
    """Run extraction over every chunk; attach source metadata to each triple."""
    all_triples = []
    for chunk in chunks:
        triples = extract_triples(chunk["text"])
        for t in triples:
            t["source"] = chunk.get("source", "")
            t["chunk_index"] = chunk.get("chunk_index", 0)
        all_triples.extend(triples)
    return all_triples
