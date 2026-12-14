"""PDF ingestion, chunking, embedding, and ChromaDB persistence pipeline."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_path(raw_path: str) -> Path:
    """Resolve relative paths against the project root."""
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def extract_and_chunk_pdf(
    pdf_path: Path, chunk_size: int, overlap: int
) -> tuple[list[str], list[str], list[dict[str, str | int]], int]:
    """Extract text page-by-page (1-indexed) and split into labeled chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at {pdf_path}. Place arthashastra_and_gita_compendium_50p.pdf there first."
        )

    reader = PdfReader(str(pdf_path))
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        for chunk_idx, chunk in enumerate(page_chunks):
            chunk_id = f"page_{page_num}_chunk_{chunk_idx}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append(
                {
                    "page": page_num,
                    "chunk_index": chunk_idx,
                    "source": pdf_path.name,
                }
            )

    return ids, documents, metadatas, len(reader.pages)


def ingest(reset: bool = False) -> None:
    """Ingest PDF chunks into persistent ChromaDB, skipping if already populated."""
    load_dotenv(PROJECT_ROOT / ".env")

    pdf_path = resolve_path(
        os.getenv("PDF_PATH", "data/arthashastra_and_gita_compendium_50p.pdf")
    )
    chroma_dir = resolve_path(os.getenv("CHROMA_DIR", "chroma_db"))
    collection_name = os.getenv("CHROMA_COLLECTION", "classical_philosophy_statecraft")
    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "150"))
    embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)

    if reset:
        existing_names = [col.name for col in client.list_collections()]
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)
            print(f"[RESET] Deleted existing collection '{collection_name}'.")

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_fn,
    )

    existing_count = collection.count()
    if existing_count > 0 and not reset:
        print(
            f"[PERSISTENCE] Reloaded existing ChromaDB collection '{collection_name}' "
            f"from disk ({chroma_dir}) with {existing_count} chunks. Skipping re-embedding."
        )
        return

    print(f"[INGEST] Reading PDF: {pdf_path}")
    ids, documents, metadatas, total_pages = extract_and_chunk_pdf(
        pdf_path, chunk_size=chunk_size, overlap=chunk_overlap
    )
    if not ids:
        raise RuntimeError(f"No extractable text found in {pdf_path}.")

    print(
        f"[INGEST] Extracted {len(ids)} chunks from {total_pages} pages "
        f"(chunk_size={chunk_size}, overlap={chunk_overlap})."
    )
    print(f"[EMBED] Generating embeddings with '{embedding_model}' and persisting to {chroma_dir}...")

    batch_size = 100
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    print(
        f"[DONE] Persisted {collection.count()} chunks into collection '{collection_name}' at {chroma_dir}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest the Arthashastra & Gita compendium PDF into ChromaDB."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and rebuild the ChromaDB collection from scratch.",
    )
    args = parser.parse_args()
    ingest(reset=args.reset)


if __name__ == "__main__":
    main()
