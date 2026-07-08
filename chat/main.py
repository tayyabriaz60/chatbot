"""Memaar chatbot API — RAG over ChromaDB + Gemini."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Avoid TensorFlow/Keras import issues on Windows when only PyTorch is needed.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import chromadb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

try:
    # Correct path when run as documented: uvicorn chat.main:app (from project root)
    from chat.gemini_client import generate_reply
except ImportError:
    # Fallback for running uvicorn main:app directly from inside chat/
    from gemini_client import generate_reply

CHROMA_DIR = Path(__file__).resolve().parent.parent / "embeddings" / "chroma_db"
WIDGET_DIR = Path(__file__).resolve().parent.parent / "widget"
COLLECTION_NAME = "memaar_content"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MAX_HISTORY_TURNS = 8
TOP_K_CHUNKS = 4

sessions: dict[str, list[dict[str, str]]] = {}

chroma_collection = None
embedding_model: SentenceTransformer | None = None


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    reply: str
    session_id: str


def trim_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(history) <= MAX_HISTORY_TURNS:
        return list(history)
    return history[-MAX_HISTORY_TURNS:]


def embed_query(user_message: str):
    if embedding_model is None:
        return None
    return embedding_model.encode(user_message, show_progress_bar=False)


def query_chroma(query_embedding) -> list[str]:
    if chroma_collection is None or query_embedding is None:
        return []

    results = chroma_collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=TOP_K_CHUNKS,
        include=["documents"],
    )

    documents = results.get("documents") or []
    if not documents or not documents[0]:
        return []

    return [doc for doc in documents[0] if doc and doc.strip()]


@asynccontextmanager
async def lifespan(_: FastAPI):
    global chroma_collection, embedding_model

    if not CHROMA_DIR.exists():
        raise RuntimeError(
            f"Chroma DB not found at {CHROMA_DIR}. Run embeddings/build_index.py first."
        )

    print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    chroma_collection = client.get_collection(name=COLLECTION_NAME)
    chunk_count = chroma_collection.count()
    print(f"Chroma collection '{COLLECTION_NAME}' loaded with {chunk_count} chunks.")

    gemini_ready = bool(os.getenv("GEMINI_API_KEY", "").strip())
    if gemini_ready:
        print("Gemini client is ready.")
    else:
        print("WARNING: GEMINI_API_KEY not set. Chat replies will use the fallback message.")

    yield


app = FastAPI(title="Memaar Chatbot API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serves the raw widget file for live testing, e.g. https://<app>.onrender.com/widget/chatbot-widget.html
if WIDGET_DIR.exists():
    app.mount("/widget", StaticFiles(directory=str(WIDGET_DIR), html=True), name="widget")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    request_start = time.perf_counter()

    session_id = request.session_id.strip()
    message = request.message.strip()

    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    if not message:
        raise HTTPException(status_code=400, detail="message is required")

    history = sessions.setdefault(session_id, [])
    trimmed_history = trim_history(history)

    t0 = time.perf_counter()
    query_embedding = embed_query(message)
    t1 = time.perf_counter()
    context_chunks = query_chroma(query_embedding)
    t2 = time.perf_counter()

    reply = generate_reply(
        user_message=message,
        chat_history=trimmed_history,
        context_chunks=context_chunks,
    )
    t3 = time.perf_counter()

    history.append({"role": "user", "content": message})
    history.append({"role": "model", "content": reply})
    sessions[session_id] = trim_history(history)

    embed_time = t1 - t0
    chroma_time = t2 - t1
    gemini_time = t3 - t2
    total_time = t3 - request_start

    print(
        f"[TIMING] embed={embed_time:.2f}s | chroma={chroma_time:.2f}s | "
        f"gemini={gemini_time:.2f}s | total={total_time:.2f}s"
    )

    return ChatResponse(reply=reply, session_id=session_id)
