"""Strategy interface for answer generation and query expansion."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class LLMProvider(ABC):
    name: str = "base"
    model: Optional[str] = None

    @abstractmethod
    def generate_answer(self, query: str, context: str, max_tokens: int) -> str:
        """Produce the final answer from the formatted retrieval context."""

    @abstractmethod
    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        """Return [query, *variations]: deduplicated, original first, at most
        variation_count + 1 items. Must not raise."""

    @property
    @abstractmethod
    def is_llm_backed(self) -> bool:
        """True when a remote LLM is used, False for the template fallback."""

    def info(self) -> Dict[str, Any]:
        return {"name": self.name, "model": self.model, "llm_backed": self.is_llm_backed}
