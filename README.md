# Project 5: Classical Philosophy & Statecraft Text Explorer

A Retrieval-Augmented Generation (RAG) system built for strict, evidence-grounded question answering over the 50-page compendium `data/arthashastra_and_gita_compendium_50p.pdf` (comprising 3 substantive reference pages—Pages 8, 19, and 36—amid 47 compliance filler pages). Out-of-corpus queries deterministically return `[not found]` with empty source citations.

---

## Architecture & Workflow

```text
+-----------------------------------------------------------------------------+
|                        OFFLINE INGESTION (ingest.py)                        |
+-----------------------------------------------------------------------------+
  data/arthashastra_and_gita_compendium_50p.pdf (50 pages)
        |
        v  pypdf.PdfReader (1-indexed page extraction)
  Page Texts (Page 1 .. Page 50)
        |
        v  Overlapping Character Splitter (chunk_size=1000, overlap=150)
  100 Chunks (IDs: page_<N>_chunk_<M>, Metadata: {page, chunk_index, source})
        |
        v  SentenceTransformerEmbeddingFunction ("all-MiniLM-L6-v2")
  Dense Vectors + Cosine Space ("hnsw:space": "cosine")
        |
        v  chromadb.PersistentClient(path="chroma_db")
  Persisted Vector Store (skips re-embedding if collection.count() > 0)

+-----------------------------------------------------------------------------+
|                         ONLINE QUERY & RAG (rag.py)                         |
+-----------------------------------------------------------------------------+
  User Question ──> Embed & Query ChromaDB (TOP_K = 5, cosine distance)
                         |
                         v
              Two-Part Relevance Gate
       dist <= 0.68  AND  dist <= min(dists) + 0.12
               /                          \
     [0 chunks pass]                [>=1 chunk passes]
            |                                |
            v                                v
     Return exact:              Build Grounded Context Block
  {"answer": "[not found]",     + Strict System Prompt (temp=0.0)
   "sources": []}                            |
                                             v
                                 LLM Provider (ollama / gemini / groq)
                                       /              \
                      contains "[not found]"        grounded text
                                 |                        |
                                 v                        v
                          Return exact:          Deduplicated Sources:
                       {"answer": "[not found]", "Page <N> (page_<N>_chunk_<M>)"
                        "sources": []}
```

---

## Technical Pipeline Details

1. **PDF Ingestion (`ingest.py`)**
   * Reads `data/arthashastra_and_gita_compendium_50p.pdf` page-by-page using `pypdf.PdfReader` with 1-indexed page numbering.
2. **Text Chunking (`ingest.py`)**
   * Splits each page with `chunk_size=1000` and `overlap=150` (`step = 850`), preserving full lists on Pages 8, 19, and 36 inside single primary chunks (`page_8_chunk_0`, `page_19_chunk_0`, `page_36_chunk_0`).
   * Assigns deterministic IDs in the format `page_<page_num>_chunk_<chunk_idx>`.
3. **Embeddings & Vector Store Persistence (`ingest.py`, `rag.py`)**
   * Uses `chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`.
   * Persists to `chroma_db/` using `chromadb.PersistentClient` with cosine distance (`metadata={"hnsw:space": "cosine"}`).
   * On subsequent runs of `ingest.py`, if `collection.count() > 0`, ingestion exits immediately without re-embedding (`--reset` rebuilds from scratch).
   * `rag.py` loads the persisted collection directly from `chroma_db/` without re-ingesting.
4. **Precision Filtering & Strict Grounding (`rag.py`)**
   * Retrieves `TOP_K=5` candidates with `documents`, `metadatas`, and `distances`.
   * Retains only chunks satisfying both `dist <= DISTANCE_THRESHOLD` (`0.68`) and `dist <= min(dists) + RELATIVE_MARGIN` (`0.12`) to prevent filler pages from entering LLM context or citations.
   * Calls the configured LLM (`ollama` default with `qwen3:8b`, or optional `gemini` / `groq`) at `temperature=0.0` with a strict context-only prompt.
   * Any empty retrieval result or response containing `[not found]` normalizes to `{"answer": "[not found]", "sources": []}`.
   * Exposes top-level `answer(question: str) -> dict` returning `{"answer": <str>, "sources": ["Page <N> (page_<N>_chunk_<M>)", ...]}`.

---

## Setup & Usage

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` if needed and verify settings:
```bash
cp .env.example .env
```
Default local configuration uses Ollama (`LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3:8b`). Optional cloud providers (`gemini`, `groq`) are also supported via `GEMINI_API_KEY` or `GROQ_API_KEY`.

### 3. Ingest PDF & Verify Persistence
```bash
# First run: extracts 100 chunks across 50 pages and persists to chroma_db/
.venv/bin/python ingest.py

# Second run: confirms reload from disk and skips re-embedding
.venv/bin/python ingest.py

# Optional: rebuild from scratch
.venv/bin/python ingest.py --reset
```

### 4. Run Assessment Evaluation
```bash
.venv/bin/python evaluate.py
```
Outputs formatted terminal results and saves `evaluation_results.json`.

### 5. Query Ad-Hoc via CLI or Python
```bash
.venv/bin/python rag.py "What are the seven constituent limbs of a sovereign state?"
```

---

## Assessment Evaluation Results

Populated directly from `evaluation_results.json` (`ollama` / `qwen3:8b`, `100` persisted chunks, `5/5` checks passed):

| Question | Expected Answer | Actual Generated Answer | Source References |
| :--- | :--- | :--- | :--- |
| **Q1:** According to the Saptanga theory section of the provided text, what are the seven constituent limbs (Prakritis) of a sovereign state? | 1. Swamin (The Sovereign Ruler or King), 2. Amatya (The Council of Ministers and High Officials), 3. Janapada (The Territory and its Settled Population), 4. Durga (The Fortified Capital and Defensive Strongholds), 5. Kosha (The Royal Treasury and Financial Reserves), 6. Danda or Bala (The Standing Army and Coercive Authority), 7. Mitra (The Steadfast Foreign Ally) — Source: Page 8 | According to the Saptanga theory section of the provided text, the seven constituent limbs (Prakritis) of a sovereign state are:<br>1. Swamin (The Sovereign Ruler or King)<br>2. Amatya (The Council of Ministers and High Officials)<br>3. Janapada (The Territory and its Settled Population)<br>4. Durga (The Fortified Capital and Defensive Strongholds)<br>5. Kosha (The Royal Treasury and Financial Reserves)<br>6. Danda or Bala (The Standing Army and Coercive Authority)<br>7. Mitra (The Steadfast Foreign Ally) | `["Page 8 (page_8_chunk_0)"]` |
| **Q2:** In which year was the Battle of Plassey fought between the British East India Company and the Nawab of Bengal? | `[not found]` | `[not found]` | `[]` |
| **Q3:** How many categories of envoys (Dutas) are identified in the text according to their level of authority, and what are their designations? | 3 categories — 1. Nisrishtarthah (Plenipotentiary Ambassador), 2. Parimitarthah (Envoy Extraordinary), 3. Shasanaharah (Royal Messenger or Bearer of Dispatches) — Source: Page 19 | Three categories of envoys (Dutas) are identified in the text according to their level of authority. Their designations are: Nisrishtarthah, Parimitarthah, and Shasanaharah. | `["Page 19 (page_19_chunk_0)"]` |
| **Q4:** What metaphor does Chapter 2 of the provided text use to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects? | A tortoise (kurma) drawing its head and limbs entirely inside its protective shell — Source: Page 36 | The metaphor used in Chapter 2 of the provided text to explain how a person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects is that of a tortoise (kurma) drawing its head and limbs entirely inside its protective shell. | `["Page 36 (page_36_chunk_0)"]` |
| **Q5:** Which political coalition won the 2024 Indian General Election? | `[not found]` | `[not found]` | `[]` |

---

## Execution Output

![Project Execution Output](assets/execution_output.png)
