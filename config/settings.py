import os
from pathlib import Path
from dotenv import load_dotenv

# Always resolve .env relative to this file, regardless of working directory
_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)

# ── Ollama (active) ───────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL: str = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:latest")
OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "llama3.2:latest")

# ── OpenAI (commented out — swap back by un-commenting and setting key) ───────
# OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
# OPENAI_LLM_MODEL: str = "gpt-4o-mini"
# OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

# ── Neo4j ─────────────────────────────────────────────────────────────────────
NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 64

# ── Retrieval ─────────────────────────────────────────────────────────────────
VECTOR_TOP_K: int = 5
GRAPH_MAX_HOPS: int = 2
