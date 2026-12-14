"""Retrieval-Augmented Generation (RAG) module with strict grounding."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import chromadb
import requests
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

SYSTEM_PROMPT = (
    "You are a strict, evidence-grounded classical philosophy and statecraft assistant.\n"
    "Answer the user's question ONLY using the facts explicitly stated in the provided Context.\n"
    "Rules:\n"
    "1. Do NOT use any external knowledge, prior training data, assumptions, or extrapolations.\n"
    "2. Include every relevant item, term, designation, or detail present in the Context that answers the question.\n"
    "3. If the Context does not contain enough information to answer the question directly, "
    "output literally: [not found]\n"
    "4. Do not add apologies, disclaimers, or extra commentary when outputting [not found]."
)

_COLLECTION_CACHE: dict[str, Any] = {}


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_collection():
    """Load the persisted ChromaDB collection directly without re-ingesting."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    chroma_dir = _resolve_path(os.getenv("CHROMA_DIR", "chroma_db"))
    collection_name = os.getenv("CHROMA_COLLECTION", "classical_philosophy_statecraft")
    embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    cache_key = f"{chroma_dir}::{collection_name}::{embedding_model}"

    if cache_key in _COLLECTION_CACHE:
        return _COLLECTION_CACHE[cache_key]

    if not chroma_dir.exists():
        raise RuntimeError(
            f"ChromaDB directory '{chroma_dir}' not found. Run 'python3 ingest.py' first."
        )

    client = chromadb.PersistentClient(path=str(chroma_dir))
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
    try:
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_fn,
        )
    except Exception as exc:
        raise RuntimeError(
            f"ChromaDB collection '{collection_name}' not found in '{chroma_dir}'. "
            "Run 'python3 ingest.py' first."
        ) from exc

    if collection.count() == 0:
        raise RuntimeError(
            f"ChromaDB collection '{collection_name}' is empty. Run 'python3 ingest.py --reset'."
        )

    _COLLECTION_CACHE[cache_key] = collection
    return collection


def _filter_results(
    ids: list[str],
    documents: list[str],
    metadatas: list[dict[str, Any]],
    distances: list[float],
    distance_threshold: float,
    relative_margin: float,
) -> list[dict[str, Any]]:
    """Apply absolute distance threshold and relative-margin filtering."""
    if not distances:
        return []

    min_dist = min(distances)
    max_allowed = min_dist + relative_margin

    kept: list[dict[str, Any]] = []
    for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances):
        if dist <= distance_threshold and dist <= max_allowed:
            page_num = meta.get("page") if meta else None
            if page_num is None:
                match = re.match(r"page_(\d+)_chunk_\d+", chunk_id)
                page_num = int(match.group(1)) if match else 0
            kept.append(
                {
                    "id": chunk_id,
                    "page": int(page_num),
                    "document": doc,
                    "distance": float(dist),
                }
            )
    return kept


def _clean_llm_output(text: str) -> str:
    """Strip any reasoning tags and surrounding whitespace."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return cleaned


def _call_ollama(user_prompt: str, temperature: float) -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    if model.startswith("qwen3"):
        payload["think"] = False

    session = requests.Session()
    if "localhost" in base_url or "127.0.0.1" in base_url:
        # Local Ollama should not route through an outbound HTTP_PROXY.
        session.trust_env = False

    resp = session.post(f"{base_url}/api/chat", json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return _clean_llm_output(data.get("message", {}).get("content", ""))


def _call_gemini(user_prompt: str, temperature: float) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env.")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        return "[not found]"
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts)
    return _clean_llm_output(text)


def _call_groq(user_prompt: str, temperature: float) -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env.")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices", [])
    if not choices:
        return "[not found]"
    return _clean_llm_output(choices[0].get("message", {}).get("content", ""))


def _generate_answer(context: str, question: str) -> str:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.0"))

    user_prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (strictly from the Context above, or output literally [not found]):"
    )

    if provider == "ollama":
        return _call_ollama(user_prompt, temperature)
    if provider == "gemini":
        return _call_gemini(user_prompt, temperature)
    if provider == "groq":
        return _call_groq(user_prompt, temperature)
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{provider}'. Expected 'ollama', 'gemini', or 'groq'."
    )


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    if not question or not question.strip():
        return {"answer": "[not found]", "sources": []}

    top_k = int(os.getenv("TOP_K", "5"))
    distance_threshold = float(os.getenv("DISTANCE_THRESHOLD", "0.68"))
    relative_margin = float(os.getenv("RELATIVE_MARGIN", "0.12"))

    collection = get_collection()
    results = collection.query(
        query_texts=[question.strip()],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    filtered = _filter_results(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        distances=distances,
        distance_threshold=distance_threshold,
        relative_margin=relative_margin,
    )

    if not filtered:
        return {"answer": "[not found]", "sources": []}

    context_blocks = [
        f"[Source: Page {item['page']} ({item['id']})]\n{item['document']}"
        for item in filtered
    ]
    context = "\n\n---\n\n".join(context_blocks)

    raw_response = _generate_answer(context=context, question=question.strip())
    if not raw_response or "[not found]" in raw_response.lower():
        return {"answer": "[not found]", "sources": []}

    sources: list[str] = []
    seen: set[str] = set()
    for item in filtered:
        ref = f"Page {item['page']} ({item['id']})"
        if ref not in seen:
            seen.add(ref)
            sources.append(ref)

    return {"answer": raw_response, "sources": sources}


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print('Usage: python3 rag.py "<question>"')
        sys.exit(1)
    print(answer(query))
