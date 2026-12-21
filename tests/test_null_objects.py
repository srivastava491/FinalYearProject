import unittest
from unittest import mock

import rag_system
from rag.pipeline.base import PipelineContext
from rag.pipeline.expander import NoOpQueryExpander
from rag.pipeline.reranker import NoOpReranker
from tests.fakes import FakeCrossEncoder, FakeEmbeddingSystem, FakeLLMProvider, hit


class NullObjectTests(unittest.TestCase):
    def test_noop_reranker_keeps_order_without_rerank_score(self):
        ctx = PipelineContext("q", 2)
        ctx.candidates = [hit(1, "a", 0.9), hit(2, "b", 0.8), hit(3, "c", 0.7)]
        out = NoOpReranker().process(ctx)
        self.assertEqual([r["id"] for r in out.results], [1, 2])
        self.assertTrue(all("rerank_score" not in r for r in out.results))
        self.assertEqual([r["similarity_score"] for r in out.results], [0.9, 0.8])
        self.assertFalse(NoOpReranker.enabled)

    def test_noop_reranker_on_empty(self):
        self.assertEqual(NoOpReranker().process(PipelineContext("q", 3)).results, [])

    def test_noop_expander(self):
        self.assertEqual(NoOpQueryExpander().process(PipelineContext("q", 3)).queries, ["q"])
        self.assertFalse(NoOpQueryExpander.enabled)


def make_rag(llm, cross_encoder, hits):
    emb = FakeEmbeddingSystem(hits)
    with mock.patch.object(rag_system, "VectorEmbeddingSystem", return_value=emb), \
         mock.patch.object(rag_system, "create_llm_provider", return_value=llm), \
         mock.patch.object(rag_system.ModelRegistry, "get_cross_encoder", return_value=cross_encoder):
        return rag_system.RAGSystem(use_groq=llm.is_llm_backed), emb


class RAGSystemFacadeTests(unittest.TestCase):
    HITS = {"q": [hit(1, "alpha " * 10, 0.9), hit(2, "beta " * 10, 0.5)]}

    def test_template_without_reranker(self):
        rag, _ = make_rag(FakeLLMProvider(llm_backed=False), None, self.HITS)
        stats = rag.get_system_stats()
        self.assertFalse(stats["groq_enabled"])
        self.assertFalse(stats["groq_available"])
        self.assertIsNone(stats["groq_model"])
        self.assertFalse(stats["reranker_enabled"])
        self.assertFalse(rag.use_groq)
        self.assertIsNone(rag.groq_service)
        self.assertIsNone(rag.reranker)
        out = rag.answer_query("q", k=5)
        self.assertEqual(out["num_sources"], 2)
        self.assertTrue(all(s["score_type"] == "similarity" for s in out["sources"]))

    def test_llm_and_reranker_enabled(self):
        llm = FakeLLMProvider(answer="final", variations=["q2"])
        ce = FakeCrossEncoder()
        rag, emb = make_rag(llm, ce, {"q": [hit(1, "short", 0.9)], "q2": [hit(2, "a longer chunk", 0.5)]})
        stats = rag.get_system_stats()
        self.assertTrue(stats["groq_enabled"])
        self.assertEqual(stats["groq_model"], "fake-model")
        self.assertTrue(stats["reranker_enabled"])
        out = rag.answer_query("q", k=5)
        self.assertEqual(out["response"], "final")
        self.assertEqual([s["score_type"] for s in out["sources"]], ["rerank", "rerank"])
        self.assertEqual({c[0] for c in emb.search_calls}, {"q", "q2"})
        self.assertEqual(llm.answer_calls[0][2], rag_system.Config.MAX_RESPONSE_TOKENS)

    def test_no_context_message_bypasses_llm(self):
        llm = FakeLLMProvider()
        rag, _ = make_rag(llm, None, {})
        out = rag.answer_query("nothing", k=5)
        self.assertIn("I couldn't find specific information about 'nothing'", out["response"])
        self.assertEqual(llm.answer_calls, [])

    def test_reranker_setter_rebuilds_pipeline(self):
        rag, _ = make_rag(FakeLLMProvider(llm_backed=False), FakeCrossEncoder(), self.HITS)
        self.assertTrue(rag.get_system_stats()["reranker_enabled"])
        rag.reranker = None
        self.assertFalse(rag.get_system_stats()["reranker_enabled"])
        self.assertTrue(all("rerank_score" not in r for r in rag.retrieve_relevant_documents("q", 5)))

    def test_generate_query_variations_delegates(self):
        llm = FakeLLMProvider(variations=["x"])
        rag, _ = make_rag(llm, None, {})
        self.assertEqual(rag.generate_query_variations("q"), ["q", "x"])


if __name__ == "__main__":
    unittest.main()
