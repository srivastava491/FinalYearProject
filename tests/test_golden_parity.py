"""Compare RAGSystem output with tests/golden/baseline.json (captured before the refactor).

Needs the real vector store and models, so it is skipped when they are missing.
Modes: A = template answers + reranker, B = template answers, reranker off.
"""
import json
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "golden" / "baseline.json"
INDEX = ROOT / "vector_store" / "nitkkr_index.faiss"

STATS_KEYS = {
    "total_chunks", "unique_documents", "total_words", "average_chunk_length", "next_chunk_id",
    "model_name", "embedding_dimension", "groq_enabled", "groq_model", "groq_available",
    "reranker_enabled",
}


@unittest.skipUnless(BASELINE.exists() and INDEX.exists(), "baseline or vector store missing")
class GoldenParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cwd = os.getcwd()
        os.chdir(ROOT)
        from rag_system import RAGSystem
        cls.baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        cls.rag = RAGSystem(use_groq=False)
        if not cls.rag.reranker:
            raise unittest.SkipTest("cross-encoder unavailable; cannot compare against baseline")

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._cwd)

    def _compare(self, mode_key, rag):
        for entry in self.baseline[mode_key]:
            q = entry["query"]
            with self.subTest(mode=mode_key, query=q):
                retrieved = rag.retrieve_relevant_documents(q, 5)
                self.assertEqual([r["id"] for r in retrieved], [r["id"] for r in entry["retrieved"]])
                for got, want in zip(retrieved, entry["retrieved"]):
                    self.assertAlmostEqual(float(got["similarity_score"]), want["similarity_score"], delta=1e-6)
                    self.assertEqual(got["chunk_text"], want["chunk_text"])
                    self.assertEqual("rerank_score" in got, "rerank_score" in want)
                self.assertEqual(rag.format_context(retrieved), entry["context"])

                answer = rag.answer_query(q, k=5)
                want = entry["answer"]
                self.assertEqual(answer["response"], want["response"])
                self.assertEqual(answer["num_sources"], want["num_sources"])
                self.assertEqual(len(answer["sources"]), len(want["sources"]))
                for g, w in zip(answer["sources"], want["sources"]):
                    for key in ("title", "url", "score_type", "content_preview"):
                        self.assertEqual(g[key], w[key])
                    self.assertAlmostEqual(float(g["score"]), w["score"], delta=1e-6)

    def test_mode_a_reranker_on(self):
        self._compare("mode_A", self.rag)
        stats = self.rag.get_system_stats()
        self.assertEqual(set(stats), STATS_KEYS)
        self.assertEqual(stats, self.baseline["stats_A"])

    def test_mode_b_reranker_off(self):
        from rag_system import RAGSystem
        rag = RAGSystem(use_groq=False)
        rag.reranker = None
        self._compare("mode_B", rag)
        stats = rag.get_system_stats()
        self.assertEqual(stats, self.baseline["stats_B"])
        self.assertFalse(stats["reranker_enabled"])


if __name__ == "__main__":
    unittest.main()
