"""
Generate a grounded answer using an LLM, given a question and hybrid context.
The context constrains the model to verified facts, reducing hallucinations.
"""

import ollama
from config.settings import OLLAMA_LLM_MODEL

# ── OpenAI (commented out) ────────────────────────────────────────────────────
# from openai import OpenAI
# from config.settings import OPENAI_API_KEY, OPENAI_LLM_MODEL
# _openai = OpenAI(api_key=OPENAI_API_KEY)

_SYSTEM = """You are a precise question-answering assistant.
Answer the user's question using ONLY the context provided below.
If the context does not contain enough information, say "I don't have enough information to answer that."
Do not fabricate facts."""

_PROMPT_TEMPLATE = """{system}

--- Context ---
{context}
--- End Context ---

Question: {question}
Answer:"""


def generate_answer(question: str, context: str) -> str:
    prompt = _PROMPT_TEMPLATE.format(system=_SYSTEM, context=context, question=question)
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
