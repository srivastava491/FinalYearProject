"""Fakes shared by the unit tests."""
from typing import Dict, List, Optional

from rag.llm.base import LLMProvider


class FakeLLMProvider(LLMProvider):
    name = "fake"
    model = "fake-model"

    def __init__(self, answer: str = "fake answer", variations: Optional[List[str]] = None,
                 llm_backed: bool = True, raise_on_answer: bool = False) -> None:
        self.answer = answer
        self.variations = variations or []
        self._llm_backed = llm_backed
        self.raise_on_answer = raise_on_answer
        self.answer_calls: List[tuple] = []
        self.expand_calls: List[tuple] = []

    @property
    def is_llm_backed(self) -> bool:
        return self._llm_backed

    def generate_answer(self, query: str, context: str, max_tokens: int) -> str:
        self.answer_calls.append((query, context, max_tokens))
        if self.raise_on_answer:
            raise RuntimeError("fake failure")
        return self.answer

    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        self.expand_calls.append((query, variation_count))
        out = [query]
        for v in self.variations:
            if v not in out:
                out.append(v)
        return out[: variation_count + 1]


class FakeGroqService:
    """Stands in for groq_llm.GroqLLMService."""
    model = "fake-groq-model"

    def __init__(self, response: str = "", rag_response: str = "rag answer", fail: bool = False) -> None:
        self.response = response
        self.rag_response = rag_response
        self.fail = fail
        self.generate_calls: List[dict] = []
        self.rag_calls: List[tuple] = []

    def generate_response(self, prompt, max_tokens=1024, temperature=0.7):
        self.generate_calls.append({"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature})
        if self.fail:
            raise RuntimeError("groq down")
        return self.response

    def generate_rag_response(self, query, context, max_tokens=1024):
        self.rag_calls.append((query, context, max_tokens))
        if self.fail:
            raise RuntimeError("groq down")
        return self.rag_response
