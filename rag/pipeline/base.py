"""Pipeline of retrieval stages (pattern 2)."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class PipelineContext:
    query: str
    k: int
    queries: List[str] = field(default_factory=list)      # set by the expander
    candidates: List[Dict] = field(default_factory=list)  # set by the retriever, reordered by the reranker
    results: List[Dict] = field(default_factory=list)     # final top-k


class Stage(ABC):
    """One step of the pipeline. ``enabled`` is False for Null Object stages."""
    enabled: bool = True

    @abstractmethod
    def process(self, ctx: PipelineContext) -> PipelineContext: ...


class Pipeline:
    def __init__(self, stages: List[Stage]) -> None:
        self.stages = list(stages)

    def run(self, ctx: PipelineContext) -> PipelineContext:
        for stage in self.stages:
            ctx = stage.process(ctx)
        return ctx
