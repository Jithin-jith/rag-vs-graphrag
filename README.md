# rag-vs-graphrag

A side-by-side comparison of **standard vector RAG** (ChromaDB) against **knowledge-graph-augmented RAG** (Neo4j GraphRAG), powered by a local Ollama LLM running on your GPU.

Ingest a document once — both pipelines index it simultaneously. Then ask questions and compare the answers, retrieved context, and response latency in a clean web UI.

---

## How It Works

| Step | Standard RAG | GraphRAG |
|---|---|---|
| **Index** | Chunk → embed → store in ChromaDB | Chunk → embed → LLM extracts `(Subject, Predicate, Object)` triples → store in Neo4j |
| **Query** | Embed question → cosine similarity → top-k chunks | Entity extraction → graph traversal + vector search → merged context |
| **Answer** | Ollama LLM over vector chunks | Ollama LLM over graph facts + vector chunks |

GraphRAG handles multi-hop questions and cross-document relationships that vector search misses.

See [SUMMARY.md](./SUMMARY.md) for detailed workflow diagrams.

---

## Stack

- **LLM + Embeddings** — [Ollama](https://ollama.com/) (local, GPU-accelerated)
- **Knowledge Graph** — [Neo4j](https://neo4j.com/) (local or Aura cloud)
- **Vector Store** — [ChromaDB](https://www.trychroma.com/) (local)
- **API** — FastAPI + uvicorn
- **Frontend** — Vanilla JS/HTML/CSS (served by FastAPI)

---

## Project Structure

```
rag-vs-graphrag/
├── config/
│   └── settings.py            # All config (model names, Neo4j URI, chunking params)
│
├── data/
│   ├── raw/                   # Drop your .txt documents here
│   └── samples/
│       └── roman_empire.txt   # Demo dataset
│
├── src/
│   ├── ingestion/
│   │   ├── loader.py          # Load .txt files into document dicts
│   │   └── chunker.py         # Sliding-window text chunker (512 chars, 64 overlap)
│   │
│   ├── extraction/
│   │   └── triple_extractor.py  # LLM prompt → (Subject, Predicate, Object) triples
│   │
│   ├── graph/
│   │   ├── neo4j_client.py    # Neo4j driver wrapper
│   │   ├── builder.py         # Upsert triples, chunks, embeddings into Neo4j
│   │   └── queries.py         # All Cypher query strings
│   │
│   ├── retrieval/
│   │   ├── graph_retriever.py  # Entity extraction + KG neighbourhood traversal
│   │   ├── vector_retriever.py # Cosine similarity over chunk embeddings
│   │   └── hybrid_retriever.py # Merge graph + vector results
│   │
│   ├── generation/
│   │   └── answer_chain.py    # Context-grounded answer generation
│   │
│   └── pipeline/
│       ├── indexing.py        # Full indexing pipeline
│       └── query.py           # Full query pipeline
│
├── rag/
│   ├── chroma_client.py       # ChromaDB client
│   ├── indexer.py             # Standard RAG indexing
│   └── retriever.py           # Standard RAG retrieval + answer
│
├── api/
│   └── app.py                 # FastAPI: /api/ingest, /api/rag, /api/graphrag
│
├── frontend/
│   ├── index.html             # Comparison UI
│   ├── app.js
│   └── style.css
│
├── scripts/
│   ├── ingest.py              # CLI: ingest a directory or inline text
│   └── ask.py                 # CLI: ask a question and get an answer
│
├── tests/                     # Fully mocked unit + integration tests
├── .env.example
├── requirements.txt
└── SUMMARY.md
```

---

## Setup

### 1. Install Ollama and pull the model

```bash
# Install Ollama (https://ollama.com/download)
curl -fsSL https://ollama.com/install.sh | sh

# Pull the default model
ollama pull llama3.2
```

Ollama automatically uses your GPU if NVIDIA drivers and CUDA are installed. Verify with:

```bash
# Should show model offloaded to CUDA, not CPU
journalctl -u ollama --no-pager -n 20 | grep -i "offload\|CUDA\|GPU"
```

### 2. Clone and install Python dependencies

```bash
git clone https://github.com/YOUR_USERNAME/rag-vs-graphrag.git
cd rag-vs-graphrag
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=llama3.2:latest
OLLAMA_EMBEDDING_MODEL=llama3.2:latest

NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_password
```

### 4. Start Neo4j

**Option A — Docker (recommended):**
```bash
docker run -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:5
```

**Option B — Neo4j Desktop:**
Download from [neo4j.com/download](https://neo4j.com/download/), create a project, start a database.

**Option C — Neo4j Aura (free cloud):**
Create a free instance at [neo4j.com/cloud/aura](https://neo4j.com/cloud/platform/aura-graph-database/) and update `NEO4J_URI` in `.env`.

### 5. Start the app

```bash
python scripts/start.py
# or directly:
uvicorn api.app:app --reload
```

Open [http://localhost:8000](http://localhost:8000).

---

## Usage

### Web UI

1. Paste text (or click **Load Sample**) and click **Ingest**
2. Type a question and click **Ask**
3. Compare RAG vs GraphRAG answers, context, and latency side by side

### CLI

```bash
# Ingest a directory of .txt files
python scripts/ingest.py --dir data/samples

# Ingest inline text
python scripts/ingest.py --text "Julius Caesar was born in Rome. He was assassinated by Brutus in 44 BC."

# Ask a question
python scripts/ask.py "Who assassinated Julius Caesar?"

# Show retrieved context
python scripts/ask.py "What did Einstein win?" --show-context
```

### Python API

```python
from src.pipeline.indexing import index_text
from src.pipeline.query import ask

index_text("Albert Einstein was born in Germany. He won the Nobel Prize in Physics.")
result = ask("Where was Einstein born?")
print(result["answer"])
```

---

## Running Tests

```bash
pytest tests/ -v
```

All tests are fully mocked — no live Neo4j or Ollama connection required.

---

## Key Design Decisions

- **Local LLM via Ollama** — no API keys or costs; full GPU acceleration via CUDA
- **In-memory cosine similarity** for vector search — no Neo4j GDS plugin required, works on any Neo4j tier
- **LLM-based entity extraction** from queries — handles paraphrasing and synonyms better than keyword matching
- **Triple + chunk dual storage** — graph gives structural reasoning; chunks give verbatim passage retrieval
- **Cypher queries centralised** in `src/graph/queries.py` — easy to audit and optimise
- **Pipelines accept an optional client** — makes testing without I/O straightforward

---

## Extending the Project

| Goal | Where to change |
|---|---|
| Use a different local model | `.env` → `OLLAMA_LLM_MODEL=mistral` (or any model from `ollama list`) |
| Use OpenAI instead of Ollama | `config/settings.py` → uncomment OpenAI block; `rag/retriever.py` → swap to OpenAI client |
| Ingest PDFs | `src/ingestion/loader.py` → add `load_pdf()` using `pypdf` |
| Add keyword search | `src/retrieval/` → new `keyword_retriever.py`, wire into `hybrid_retriever.py` |
| Stream answers | `src/generation/answer_chain.py` → use Ollama streaming API |
| Persist embeddings to a dedicated vector DB | Replace `rag/retriever.py` with a Pinecone/Weaviate client |
