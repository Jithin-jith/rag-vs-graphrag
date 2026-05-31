"""
FastAPI backend — exposes three endpoints:
  POST /api/ingest        ingest text into both ChromaDB (RAG) and Neo4j (GraphRAG)
  POST /api/rag           query standard ChromaDB RAG
  POST /api/graphrag      query GraphRAG (Neo4j graph + vector hybrid)
"""

import time
import sys
from pathlib import Path

# Allow imports from project root regardless of working directory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag.chroma_client import get_client, get_collection
from rag import indexer as rag_indexer
from rag import retriever as rag_retriever
from src.pipeline.indexing import index_text as graphrag_index_text
from src.pipeline.query import ask as graphrag_ask
from src.graph.neo4j_client import Neo4jClient

app = FastAPI(title="RAG vs GraphRAG Comparison")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")


@app.get("/")
def serve_ui():
    return FileResponse(str(_FRONTEND_DIR / "index.html"))


# ── Request / Response models ─────────────────────────────────────────────────

class IngestRequest(BaseModel):
    text: str
    source: str = "user_input"


class QueryRequest(BaseModel):
    question: str


class IngestResponse(BaseModel):
    rag_chunks: int
    graphrag_chunks: int
    graphrag_triples: int
    message: str


class RagResponse(BaseModel):
    answer: str
    chunks: list[dict]
    elapsed_ms: float


class GraphRagResponse(BaseModel):
    answer: str
    graph_context: str
    vector_chunks: list[dict]
    elapsed_ms: float


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/api/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    # 1. ChromaDB (standard RAG)
    chroma = get_client()
    collection = get_collection(chroma)
    rag_stats = rag_indexer.index_text(req.text, collection, source=req.source)

    # 2. Neo4j (GraphRAG)
    try:
        graphrag_stats = graphrag_index_text(req.text, source=req.source)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"GraphRAG ingestion failed: {e}")

    return IngestResponse(
        rag_chunks=rag_stats["chunks"],
        graphrag_chunks=graphrag_stats["chunks"],
        graphrag_triples=graphrag_stats["triples"],
        message="Ingested into both RAG (ChromaDB) and GraphRAG (Neo4j) successfully.",
    )


@app.post("/api/rag", response_model=RagResponse)
def rag_query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chroma = get_client()
    collection = get_collection(chroma)

    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents ingested yet. Please ingest text first.")

    t0 = time.perf_counter()
    chunks = rag_retriever.retrieve(req.question, collection)
    response_text = rag_retriever.answer(req.question, chunks)
    elapsed = (time.perf_counter() - t0) * 1000

    return RagResponse(answer=response_text, chunks=chunks, elapsed_ms=round(elapsed, 1))


@app.post("/api/graphrag", response_model=GraphRagResponse)
def graphrag_query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        t0 = time.perf_counter()
        with Neo4jClient() as client:
            result = graphrag_ask(req.question, client=client)
        elapsed = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"GraphRAG query failed: {e}")

    return GraphRagResponse(
        answer=result["answer"],
        graph_context=result["graph_context"],
        vector_chunks=result["vector_chunks"],
        elapsed_ms=round(elapsed, 1),
    )


@app.get("/api/health")
def health():
    return {"status": "ok"}
