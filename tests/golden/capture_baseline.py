"""Capture pre-refactor behaviour of RAGSystem into tests/golden/baseline.json.

Run from the project root:  python tests/golden/capture_baseline.py
Mode A: template answers, reranker on.   Mode B: template answers, reranker off.
Mode C (only if GROQ_API_KEY is set): Groq on; records the expansions used and the answer.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rag_system import RAGSystem  # noqa: E402
from config import Config  # noqa: E402


def clean(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def run_mode(rag, queries):
    out = []
    for q in queries:
        retrieved = rag.retrieve_relevant_documents(q["query"], 5)
        answer = rag.answer_query(q["query"], k=5)
        out.append({
            "id": q["id"],
            "query": q["query"],
            "retrieved": clean(retrieved),
            "answer": clean(answer),
            "context": rag.format_context(retrieved),
        })
    return out


def main():
    queries = json.loads((ROOT / "tests/golden/queries.json").read_text(encoding="utf-8"))
    result = {"commit_note": "captured before design-pattern refactor"}

    rag = RAGSystem(use_groq=False)
    result["stats_A"] = clean(rag.get_system_stats())
    result["mode_A"] = run_mode(rag, queries)

    rag.reranker = None
    result["stats_B"] = clean(rag.get_system_stats())
    result["mode_B"] = run_mode(rag, queries)

    if Config.GROQ_API_KEY:
        rag_c = RAGSystem(use_groq=True)
        service = rag_c.groq_service
        if not (rag_c.use_groq and service and service.test_connection()):
            print("Skipping Mode C: Groq is not usable (bad key, or the model in GROQ_MODEL is unavailable). "
                  "Set a working GROQ_MODEL in .env and rerun.")
        else:
            recorded = {}
            llm = rag_c.llm
            orig = llm.expand_query

            def spy(query, variation_count=3):
                v = orig(query, variation_count)
                recorded[query] = v
                return v

            llm.expand_query = spy   # the pipeline's expander calls the provider directly
            result["stats_C"] = clean(rag_c.get_system_stats())
            result["mode_C"] = run_mode(rag_c, queries)
            result["mode_C_expansions"] = recorded

    out = ROOT / "tests/golden/baseline.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
