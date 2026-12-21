"""Vector retrieval stage: search every expanded query and merge by chunk id."""
import logging
from typing import Dict

from rag.pipeline.base import PipelineContext, Stage

logger = logging.getLogger(__name__)


class Retriever(Stage):
    def __init__(self, embedding_system) -> None:
        self.embedding_system = embedding_system

    def process(self, ctx: PipelineContext) -> PipelineContext:
        queries = ctx.queries or [ctx.query]
        initial_k = max(20, ctx.k * 2)
        aggregated: Dict[int, Dict] = {}

        for expanded_query in queries:
            results = self.embedding_system.search(expanded_query, k=initial_k)
            for result in results:
                chunk_id = result.get('id')
                if chunk_id is None:
                    # Fall back to using hash of chunk text if ID missing
                    chunk_id = hash(result.get('chunk_text', expanded_query))
                    result['id'] = chunk_id

                existing = aggregated.get(chunk_id)
                current_score = result.get('similarity_score', 0.0)

                if not existing or current_score > existing.get('similarity_score', 0.0):
                    result['matched_query'] = expanded_query
                    aggregated[chunk_id] = result

        ctx.candidates = list(aggregated.values())
        ctx.results = ctx.candidates[:ctx.k]
        if not ctx.candidates:
            logger.info("Found 0 chunks.")
        return ctx
