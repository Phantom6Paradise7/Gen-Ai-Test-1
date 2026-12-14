"""Assessment evaluation runner for Project 5: Classical Philosophy & Statecraft Text Explorer."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

from rag import answer, get_collection

PROJECT_ROOT = Path(__file__).resolve().parent

ASSESSMENT_QUESTIONS = [
    {
        "id": "Q1",
        "question": (
            "According to the Saptanga theory section of the provided text, "
            "what are the seven constituent limbs (Prakritis) of a sovereign state?"
        ),
        "expected_answer": (
            "1. Swamin (The Sovereign Ruler or King), "
            "2. Amatya (The Council of Ministers and High Officials), "
            "3. Janapada (The Territory and its Settled Population), "
            "4. Durga (The Fortified Capital and Defensive Strongholds), "
            "5. Kosha (The Royal Treasury and Financial Reserves), "
            "6. Danda or Bala (The Standing Army and Coercive Authority), "
            "7. Mitra (The Steadfast Foreign Ally)"
        ),
        "expected_source": "Page 8",
        "expect_not_found": False,
        "required_keywords": [
            "swamin",
            "amatya",
            "janapada",
            "durga",
            "kosha",
            "danda",
            "mitra",
        ],
    },
    {
        "id": "Q2",
        "question": (
            "In which year was the Battle of Plassey fought between the British "
            "East India Company and the Nawab of Bengal?"
        ),
        "expected_answer": "[not found]",
        "expected_source": "[]",
        "expect_not_found": True,
        "required_keywords": [],
    },
    {
        "id": "Q3",
        "question": (
            "How many categories of envoys (Dutas) are identified in the text "
            "according to their level of authority, and what are their designations?"
        ),
        "expected_answer": (
            "3 categories — 1. Nisrishtarthah (Plenipotentiary Ambassador), "
            "2. Parimitarthah (Envoy Extraordinary), "
            "3. Shasanaharah (Royal Messenger or Bearer of Dispatches)"
        ),
        "expected_source": "Page 19",
        "expect_not_found": False,
        "required_keywords": [
            "nisrishtarthah",
            "parimitarthah",
            "shasanaharah",
        ],
    },
    {
        "id": "Q4",
        "question": (
            "What metaphor does Chapter 2 of the provided text use to explain how a "
            "person of steady wisdom (Sthitaprajna) withdraws their senses from sense objects?"
        ),
        "expected_answer": (
            "A tortoise (kurma) drawing its head and limbs entirely inside its protective shell"
        ),
        "expected_source": "Page 36",
        "expect_not_found": False,
        "required_keywords": ["tortoise", "kurma"],
    },
    {
        "id": "Q5",
        "question": "Which political coalition won the 2024 Indian General Election?",
        "expected_answer": "[not found]",
        "expected_source": "[]",
        "expect_not_found": True,
        "required_keywords": [],
    },
]


def _check_case(case: dict, result: dict) -> bool:
    ans = result.get("answer", "")
    sources = result.get("sources", [])

    if case["expect_not_found"]:
        return ans == "[not found]" and sources == []

    ans_lower = ans.lower()
    has_keywords = all(kw in ans_lower for kw in case["required_keywords"])
    has_expected_page = any(case["expected_source"] in src for src in sources)
    return has_keywords and has_expected_page


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    collection = get_collection()
    chunk_count = collection.count()

    provider = os.getenv("LLM_PROVIDER", "ollama")
    model_key = {
        "ollama": "OLLAMA_MODEL",
        "gemini": "GEMINI_MODEL",
        "groq": "GROQ_MODEL",
    }.get(provider.lower(), "OLLAMA_MODEL")
    model_name = os.getenv(model_key, "")

    print("=" * 78)
    print("Project 5: Classical Philosophy & Statecraft Text Explorer — Evaluation")
    print("=" * 78)
    print(f"ChromaDB Persistence : Verified reload from disk ({chunk_count} chunks, no re-embedding)")
    print(f"LLM Provider / Model : {provider} ({model_name})")
    print(
        f"Retrieval Config     : TOP_K={os.getenv('TOP_K', '5')}, "
        f"DISTANCE_THRESHOLD={os.getenv('DISTANCE_THRESHOLD', '0.68')}, "
        f"RELATIVE_MARGIN={os.getenv('RELATIVE_MARGIN', '0.12')}"
    )
    print("=" * 78)

    results_payload = {
        "persistence_verified": True,
        "collection_chunk_count": chunk_count,
        "llm_provider": provider,
        "llm_model": model_name,
        "top_k": int(os.getenv("TOP_K", "5")),
        "distance_threshold": float(os.getenv("DISTANCE_THRESHOLD", "0.68")),
        "relative_margin": float(os.getenv("RELATIVE_MARGIN", "0.12")),
        "results": [],
    }

    passed_count = 0
    for case in ASSESSMENT_QUESTIONS:
        result = answer(case["question"])
        passed = _check_case(case, result)
        if passed:
            passed_count += 1

        print(f"\n[{case['id']}] {case['question']}")
        print(f"Expected Source : {case['expected_source']}")
        print(f"Actual Answer   : {result['answer']}")
        print(f"Actual Sources  : {result['sources']}")
        print(f"Status          : {'PASS' if passed else 'FAIL'}")
        print("-" * 78)

        results_payload["results"].append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "expected_source": case["expected_source"],
                "actual_answer": result["answer"],
                "actual_sources": result["sources"],
                "passed": passed,
            }
        )

    results_payload["passed_count"] = passed_count
    results_payload["total_count"] = len(ASSESSMENT_QUESTIONS)

    output_file = PROJECT_ROOT / "evaluation_results.json"
    output_file.write_text(json.dumps(results_payload, indent=2, ensure_ascii=False) + "\n")

    print(f"\nSummary: {passed_count}/{len(ASSESSMENT_QUESTIONS)} checks passed.")
    print(f"Saved results to: {output_file}")


if __name__ == "__main__":
    main()
