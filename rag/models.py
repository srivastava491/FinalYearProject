"""Process-wide cache for slow-to-load models (pattern 5: cached loader)."""
import logging
import threading
from typing import Any, Callable, Dict, Optional, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_ST = "sentence_transformer"
_CE = "cross_encoder"


class ModelRegistry:
    """Thread-safe cache keyed by model name.

    Not a classic Singleton: a class-level registry with a lock so tests can
    call ``clear()`` and inject ``_loader_override(kind, name)``.
    """

    _lock = threading.RLock()
    _sentence_transformers: Dict[str, Any] = {}
    _cross_encoders: Dict[str, Any] = {}
    _failed: Set[Tuple[str, str]] = set()
    _loader_override: Optional[Callable[[str, str], Any]] = None

    @classmethod
    def get_sentence_transformer(cls, name: str) -> Optional[Any]:
        """Return a cached SentenceTransformer, or None if the package is missing.

        A failure other than a missing package propagates (unchanged behaviour of
        VectorEmbeddingSystem before the registry existed).
        """
        cached = cls._sentence_transformers.get(name)
        if cached is not None:
            return cached
        with cls._lock:
            cached = cls._sentence_transformers.get(name)
            if cached is not None:
                return cached
            if (_ST, name) in cls._failed:
                return None
            try:
                if cls._loader_override is not None:
                    model = cls._loader_override(_ST, name)
                else:
                    from sentence_transformers import SentenceTransformer  # type: ignore
                    logger.info(f"Loading sentence transformer model: {name}")
                    model = SentenceTransformer(name)
            except (ImportError, ModuleNotFoundError):
                logger.warning("sentence-transformers not available. Using TF-IDF fallback.")
                cls._failed.add((_ST, name))
                return None
            cls._sentence_transformers[name] = model
            return model

    @classmethod
    def get_cross_encoder(cls, name: str = DEFAULT_CROSS_ENCODER) -> Optional[Any]:
        """Return a cached CrossEncoder, or None if it cannot be loaded."""
        cached = cls._cross_encoders.get(name)
        if cached is not None:
            return cached
        with cls._lock:
            cached = cls._cross_encoders.get(name)
            if cached is not None:
                return cached
            if (_CE, name) in cls._failed:
                return None
            try:
                if cls._loader_override is not None:
                    model = cls._loader_override(_CE, name)
                else:
                    from sentence_transformers import CrossEncoder  # type: ignore
                    model = CrossEncoder(name)
                logger.info("Loaded Cross-Encoder reranker model successfully.")
            except (ImportError, ModuleNotFoundError):
                logger.warning("sentence-transformers not installed. Reranking will be disabled.")
                cls._failed.add((_CE, name))
                return None
            except Exception as exc:
                logger.warning(f"Could not load reranker model: {exc}. Reranking will be disabled.")
                cls._failed.add((_CE, name))
                return None
            cls._cross_encoders[name] = model
            return model

    @classmethod
    def clear(cls) -> None:
        """Forget everything (tests only)."""
        with cls._lock:
            cls._sentence_transformers.clear()
            cls._cross_encoders.clear()
            cls._failed.clear()
            cls._loader_override = None
