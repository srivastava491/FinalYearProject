import unittest

from rag.pipeline.base import Pipeline, PipelineContext, Stage
from rag.pipeline.expander import LLMQueryExpander
from rag.pipeline.reranker import CrossEncoderReranker
from rag.pipeline.retriever import Retriever
from tests.fakes import FakeCrossEncoder, FakeEmbeddingSystem, FakeLLMProvider, hit


class RecordingStage(Stage):
    def __init__(self, name, log):
        self.name, self.log = name, log

    def process(self, ctx):
        self.log.append(self.name)
        return ctx


class PipelineTests(unittest.TestCase):
    def test_stages_run_in_order(self):
        log = []
        Pipeline([RecordingStage("a", log), RecordingStage("b", log), RecordingStage("c", log)]).run(
            PipelineContext("q", 5))
        self.assertEqual(log, ["a", "b", "c"])

    def test_expander_uses_provider(self):
        llm = FakeLLMProvider(variations=["v1", "v2"])
        ctx = LLMQueryExpander(llm, variation_count=3).process(PipelineContext("q", 5))
        self.assertEqual(ctx.queries, ["q", "v1", "v2"])
        self.assertEqual(llm.expand_calls, [("q", 3)])

    def test_retriever_merges_by_id_keeping_best_score(self):
        emb = FakeEmbeddingSystem({
            "q": [hit(1, "one", 0.5), hit(2, "two", 0.4)],
            "v": [hit(1, "one", 0.9), hit(3, "three", 0.1)],
        })
        ctx = PipelineContext("q", 3)
        ctx.queries = ["q", "v"]
        out = Retriever(emb).process(ctx)
        by_id = {r["id"]: r for r in out.candidates}
        self.assertEqual(set(by_id), {1, 2, 3})
        self.assertEqual(by_id[1]["similarity_score"], 0.9)
        self.assertEqual(by_id[1]["matched_query"], "v")
        self.assertEqual(by_id[2]["matched_query"], "q")
        self.assertEqual([c[1] for c in emb.search_calls], [20, 20])  # max(20, 2*3)
        self.assertEqual(len(out.results), 3)

    def test_retriever_initial_k_scales_with_k(self):
        emb = FakeEmbeddingSystem({"q": [hit(1, "x", 1.0)]})
        ctx = PipelineContext("q", 15)
        ctx.queries = ["q"]
        Retriever(emb).process(ctx)
        self.assertEqual(emb.search_calls[0][1], 30)

    def test_retriever_assigns_hash_id_when_missing(self):
        emb = FakeEmbeddingSystem({"q": [{"chunk_text": "abc", "similarity_score": 1.0}]})
        ctx = PipelineContext("q", 5)
        ctx.queries = ["q"]
        out = Retriever(emb).process(ctx)
        self.assertEqual(out.candidates[0]["id"], hash("abc"))

    def test_empty_results_skip_predict(self):
        ce = FakeCrossEncoder()
        ctx = PipelineContext("q", 5)
        ctx.queries = ["q"]
        out = Pipeline([Retriever(FakeEmbeddingSystem()), CrossEncoderReranker(ce)]).run(ctx)
        self.assertEqual(out.results, [])
        self.assertEqual(ce.calls, [])

    def test_reranker_sorts_truncates_and_overwrites_similarity(self):
        ce = FakeCrossEncoder(rule=lambda q, t: {"a": 1.0, "b": 3.0, "c": 2.0}[t])
        ctx = PipelineContext("orig", 2)
        ctx.candidates = [hit(1, "a", 0.9), hit(2, "b", 0.8), hit(3, "c", 0.7)]
        out = CrossEncoderReranker(ce).process(ctx)
        self.assertEqual([r["id"] for r in out.results], [2, 3])
        self.assertEqual([r["similarity_score"] for r in out.results], [3.0, 2.0])
        self.assertTrue(all("rerank_score" in r for r in out.results))
        self.assertTrue(all(q == "orig" for q, _ in ce.calls[0]))  # scores the ORIGINAL query

    def test_reranker_failure_falls_back_to_unreranked_topk(self):
        ctx = PipelineContext("q", 2)
        ctx.candidates = [hit(1, "a", 0.9), hit(2, "b", 0.8), hit(3, "c", 0.7)]
        out = CrossEncoderReranker(FakeCrossEncoder(fail=True)).process(ctx)
        self.assertEqual([r["id"] for r in out.results], [1, 2])
        self.assertTrue(all("rerank_score" not in r for r in out.results))


if __name__ == "__main__":
    unittest.main()
