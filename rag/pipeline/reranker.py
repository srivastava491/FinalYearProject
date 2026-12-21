"""Reranking stages (the no-op variant is the Null Object)."""
import logging

from rag.pipeline.base import PipelineContext, Stage

logger = logging.getLogger(__name__)


class Reranker(Stage):
    """Interface marker: turns ``ctx.candidates`` into ``ctx.results`` (top-k)."""


class CrossEncoderReranker(Reranker):
    enabled = True

    def __init__(self, model) -> None:
        self.model = model

    def process(self, ctx: PipelineContext) -> PipelineContext:
        results = ctx.candidates
        if not results:
            ctx.results = []
            return ctx

        logger.info(f"Reranking {len(results)} candidates...")
        pairs = [(ctx.query, result['chunk_text']) for result in results]

        try:
            scores = self.model.predict(pairs)

            for i, result in enumerate(results):
                result['rerank_score'] = scores[i]

            results.sort(key=lambda x: x['rerank_score'], reverse=True)

            final_results = results[:ctx.k]
            logger.info(f"Found {len(final_results)} reranked results.")

            for res in final_results:
                res['similarity_score'] = res.get('rerank_score', res.get('similarity_score', 0))

            ctx.results = final_results
        except Exception as e:
            logger.warning(f"Reranking failed: {e}. Falling back to similarity scores.")
            ctx.results = results[:ctx.k]
        return ctx


class NoOpReranker(Reranker):
    enabled = False

    def process(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.candidates:
            logger.info(f"Found {len(ctx.candidates)} results (no reranking).")
        ctx.results = ctx.candidates[:ctx.k]
        return ctx
