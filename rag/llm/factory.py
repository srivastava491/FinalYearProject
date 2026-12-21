"""Factory for LLM providers (pattern 4)."""
import logging
from typing import Callable, Dict, Optional, Type

import groq_llm
from config import Config
from rag.llm.base import LLMProvider
from rag.llm.groq_provider import GroqProvider
from rag.llm.template_provider import TemplateProvider

logger = logging.getLogger(__name__)

Builder = Callable[[Type[Config], Optional[str]], LLMProvider]


def _build_template(config: Type[Config], model: Optional[str]) -> LLMProvider:
    return TemplateProvider()


def _build_groq(config: Type[Config], model: Optional[str]) -> LLMProvider:
    model = model or config.GROQ_MODEL
    try:
        service = groq_llm.create_groq_service(api_key=config.GROQ_API_KEY, model=model)
    except Exception as e:  # create_groq_service already swallows errors; defensive
        logger.warning(f"Failed to initialize Groq service: {e}. Falling back to template-based responses.")
        return TemplateProvider()
    if service is None:
        logger.warning("Failed to initialize Groq service. Falling back to template-based responses.")
        return TemplateProvider()
    logger.info(f"Groq LLM service initialized with model: {model}")
    return GroqProvider(service)


_BUILDERS: Dict[str, Builder] = {"groq": _build_groq, "template": _build_template}


def register_provider(name: str, builder: Builder) -> None:
    _BUILDERS[name] = builder


def create_llm_provider(name: str = "groq",
                        config: Type[Config] = Config,
                        model: Optional[str] = None) -> LLMProvider:
    """name: "groq" | "template" | "auto" | any registered name.

    "groq" falls back to TemplateProvider (with a warning) when the SDK, key or
    client is unavailable. "auto" picks groq when a key is configured.
    An unknown name raises ValueError (programmer error).
    """
    if name == "auto":
        name = "groq" if config.GROQ_API_KEY else "template"
    builder = _BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown LLM provider: {name!r}. Known: {sorted(_BUILDERS)}")
    return builder(config, model)
