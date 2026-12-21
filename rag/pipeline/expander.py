"""Query expansion stages (the no-op variant is the Null Object)."""
from rag.llm.base import LLMProvider
from rag.pipeline.base import PipelineContext, Stage


class QueryExpander(Stage):
    """Interface marker: sets ``ctx.queries``."""


class LLMQueryExpander(QueryExpander):
    enabled = True

    def __init__(self, llm: LLMProvider, variation_count: int = 3) -> None:
        self.llm = llm
        self.variation_count = variation_count

    def process(self, ctx: PipelineContext) -> PipelineContext:
        ctx.queries = self.llm.expand_query(ctx.query, self.variation_count)
        return ctx


class NoOpQueryExpander(QueryExpander):
    enabled = False

    def process(self, ctx: PipelineContext) -> PipelineContext:
        ctx.queries = [ctx.query]
        return ctx
