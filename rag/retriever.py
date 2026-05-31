"""Standard RAG: embed query → ChromaDB similarity search → LLM answer."""

import ollama
from config.settings import OLLAMA_EMBEDDING_MODEL, OLLAMA_LLM_MODEL, VECTOR_TOP_K

# ── OpenAI (commented out) ────────────────────────────────────────────────────
# from openai import OpenAI
# from config.settings import OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL, OPENAI_LLM_MODEL
# _openai = OpenAI(api_key=OPENAI_API_KEY)

_SYSTEM = """You are a precise question-answering assistant.
Answer the user's question using ONLY the context provided.
If the context does not contain enough information, say "I don't have enough information to answer that."
Do not fabricate facts."""


def _embed(text: str) -> list[float]:
    response = ollama.embed(model=OLLAMA_EMBEDDING_MODEL, input=text)
    return response.embeddings[0]
    # ── OpenAI equivalent (commented out) ─────────────────────────────────────
    # resp = _openai.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=text)
    # return resp.data[0].embedding


def retrieve(question: str, collection, top_k: int = VECTOR_TOP_K) -> list[dict]:
    """Return top-k similar chunks from ChromaDB."""
    if collection.count() == 0:
        return []
    query_emb = _embed(question)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": doc,
            "source": meta.get("source", ""),
            "score": round(1 - dist, 4),
        })
    return chunks


def answer(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in chunks
    )
    prompt = f"{_SYSTEM}\n\n--- Context ---\n{context}\n--- End ---\n\nQuestion: {question}\nAnswer:"
    resp = ollama.chat(
        model=OLLAMA_LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2},
    )
    # ── OpenAI equivalent (commented out) ─────────────────────────────────────
    # resp = _openai.chat.completions.create(
    #     model=OPENAI_LLM_MODEL,
    #     messages=[{"role": "user", "content": prompt}],
    #     temperature=0.2,
    # )
    # return resp.choices[0].message.content or ""

    return resp.message.content or ""
