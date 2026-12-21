"""Template-based answers: the fallback when no LLM is available."""
from typing import List

from rag.llm.base import LLMProvider


class TemplateProvider(LLMProvider):
    name = "template"
    model = None
    is_llm_backed = False

    def generate_answer(self, query: str, context: str, max_tokens: int = 0) -> str:
        response = f"Based on the information from NIT Kurukshetra's website, here's what I found regarding '{query}':\n\n"

        # Extract key information from context
        sources = context.split("[Source")
        relevant_info = []

        for source in sources[1:]:  # Skip the first empty split
            lines = source.strip().split('\n')
            content_line = None
            for line in lines:
                if line.startswith("Content:"):
                    content_line = line.replace("Content:", "").strip()
                    break
            if content_line and len(content_line) > 20:  # Only include substantial content
                relevant_info.append(content_line)

        # Combine relevant information
        if relevant_info:
            response += "\n".join(f"• {info}" for info in relevant_info[:3])  # Limit to top 3 points
            response += "\n\nFor more detailed information, you can visit the official NIT Kurukshetra website."
        else:
            response += "The retrieved information appears to be limited. Please try a more specific query or check the official website for comprehensive details."

        return response

    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        return [query]
