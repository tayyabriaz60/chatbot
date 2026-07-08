"""
Build a local ChromaDB vector index from crawled memaar.pk markdown pages.
Run from this folder: python build_index.py
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

# Avoid TensorFlow/Keras import issues on Windows when only PyTorch is needed.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import chromadb
from sentence_transformers import SentenceTransformer

PAGES_DIR = Path(__file__).resolve().parent.parent / "data" / "pages"
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "memaar_content"
MODEL_NAME = "all-MiniLM-L6-v2"

MIN_CHUNK_CHARS = 50
TARGET_MIN_CHARS = 500
TARGET_MAX_CHARS = 800
OVERLAP_CHARS = 100


def parse_markdown_file(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    source_url = ""
    if lines and lines[0].startswith("# Source:"):
        source_url = lines[0].replace("# Source:", "", 1).strip()
        content = "\n".join(lines[1:]).strip()
    else:
        content = text.strip()

    return source_url, content


def chunk_text(text: str) -> list[str]:
    """Split text into ~500-800 char chunks with ~100 char overlap at word boundaries."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(words):
        chunk_words: list[str] = []
        length = 0
        idx = start

        while idx < len(words):
            word = words[idx]
            extra = len(word) + (1 if chunk_words else 0)

            if chunk_words and length + extra > TARGET_MAX_CHARS and length >= TARGET_MIN_CHARS:
                break

            if not chunk_words and length + extra > TARGET_MAX_CHARS:
                chunk_words.append(word)
                idx += 1
                break

            chunk_words.append(word)
            length += extra
            idx += 1

            if length >= TARGET_MAX_CHARS:
                break

        chunk = " ".join(chunk_words).strip()
        if len(chunk) >= MIN_CHUNK_CHARS:
            chunks.append(chunk)

        if idx >= len(words):
            break

        overlap_len = 0
        overlap_start = idx
        while overlap_start > start and overlap_len < OVERLAP_CHARS:
            overlap_start -= 1
            overlap_len += len(words[overlap_start]) + 1

        if overlap_start <= start:
            start = idx
        else:
            start = overlap_start

    return chunks


def make_chunk_id(source_url: str, chunk_index: int, chunk_text_value: str) -> str:
    digest = hashlib.sha256(f"{source_url}|{chunk_index}|{chunk_text_value}".encode()).hexdigest()
    return digest[:32]


def main() -> None:
    md_files = sorted(PAGES_DIR.glob("*.md"))
    if not md_files:
        raise SystemExit(f"No markdown files found in {PAGES_DIR}")

    print(f"Loading model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    all_ids: list[str] = []
    all_documents: list[str] = []
    all_metadatas: list[dict[str, str]] = []
    files_processed = 0

    for md_path in md_files:
        source_url, content = parse_markdown_file(md_path)
        if not content:
            print(f"[SKIP] Empty file: {md_path.name}")
            continue

        file_chunks = chunk_text(content)
        if not file_chunks:
            print(f"[SKIP] No valid chunks: {md_path.name}")
            continue

        files_processed += 1
        for i, chunk in enumerate(file_chunks):
            chunk_id = make_chunk_id(source_url or md_path.name, i, chunk)
            all_ids.append(chunk_id)
            all_documents.append(chunk)
            all_metadatas.append(
                {
                    "source_url": source_url or md_path.name,
                    "source_file": md_path.name,
                    "chunk_index": str(i),
                }
            )

        print(f"[OK] {md_path.name}: {len(file_chunks)} chunks")

    if not all_documents:
        raise SystemExit("No chunks to index.")

    print(f"\nEncoding {len(all_documents)} chunks...")
    embeddings = model.encode(all_documents, show_progress_bar=True, batch_size=32)
    embeddings_list = [emb.tolist() for emb in embeddings]

    if CHROMA_DIR.exists():
        try:
            shutil.rmtree(CHROMA_DIR)
        except PermissionError as exc:
            raise SystemExit(
                f"\nCould not delete {CHROMA_DIR} because a file inside it is still "
                "open by another process (likely the FastAPI server).\n"
                "Stop the running 'uvicorn chat.main:app' server first, then re-run "
                "this script.\n"
                f"Original error: {exc}"
            ) from exc

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    batch_size = 100
    for i in range(0, len(all_ids), batch_size):
        end = i + batch_size
        collection.add(
            ids=all_ids[i:end],
            documents=all_documents[i:end],
            embeddings=embeddings_list[i:end],
            metadatas=all_metadatas[i:end],
        )

    count = collection.count()
    chroma_exists = CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir())

    print("\n=== Summary ===")
    print(f"Files processed: {files_processed}")
    print(f"Total chunks created: {len(all_documents)}")
    print(f"Chroma collection '{COLLECTION_NAME}' count: {count}")
    if chroma_exists:
        print(f"Chroma DB saved successfully to: {CHROMA_DIR}")
    else:
        print(f"WARNING: Chroma DB path missing or empty: {CHROMA_DIR}")


if __name__ == "__main__":
    main()
