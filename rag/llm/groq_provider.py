"""Groq-backed provider wrapping groq_llm.GroqLLMService."""
import logging
from typing import List

from rag.llm.base import LLMProvider
from rag.llm.template_provider import TemplateProvider

logger = logging.getLogger(__name__)

# Reasoning models (e.g. openai/gpt-oss-*) spend part of the budget on hidden reasoning, so 128 tokens
# often left no visible output. The prompt still asks for a few short queries, so the extra budget is
# only used when the model needs it.
EXPANSION_MAX_TOKENS = 1024


class GroqProvider(LLMProvider):
    name = "groq"
    is_llm_backed = True

    def __init__(self, service) -> None:
        self.service = service
        self.model = getattr(service, "model", None)
        self._fallback = TemplateProvider()

    def generate_answer(self, query: str, context: str, max_tokens: int) -> str:
        try:
            return self.service.generate_rag_response(query, context, max_tokens=max_tokens)
        except Exception as e:
            logger.warning(f"Groq LLM generation failed: {e}. Falling back to template-based response.")
            return self._fallback.generate_answer(query, context, max_tokens)

    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        prompt = f"""You are an AI assistant helping to search a university knowledge base.
Generate {variation_count} different search queries based on the user question below.
Return ONLY the queries separated by newlines. Do not include numbering or explanations.

User Question: {query}"""

        try:
            response = self.service.generate_response(prompt, max_tokens=EXPANSION_MAX_TOKENS, temperature=0.7)
            variations = [line.strip() for line in response.split("\n") if line.strip()]

            deduped: List[str] = []
            for cand in [query] + variations:
                if cand not in deduped:
                    deduped.append(cand)
                if len(deduped) >= variation_count + 1:
                    break

            logger.info(f"Generated query variations: {deduped}")
            return deduped
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}. Using original query.")
            return [query]
