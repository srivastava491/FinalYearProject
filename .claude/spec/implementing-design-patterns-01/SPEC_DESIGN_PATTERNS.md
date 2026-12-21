# SPEC: Refactoring the NIT KKR RAG system with design patterns

- Branch: `implementing-design-patterns` (from `main` @ `af358df`)
- Status: specification only. **No code has been changed.**
- Line numbers refer to the files at `af358df`. They will drift as steps land. Use the function names as the stable anchor.
- Runtime: Python 3.10.6, `faiss-cpu 1.12.0`, `sentence-transformers 5.1.2`.

## 0. Goals and constraints

1. Replace the `use_groq` / `if self.reranker` / template branching with polymorphism.
2. Keep every public name and behavior that `main.py`, `streamlit_app.py` and `setup_groq.py` use (section 9).
3. The app must run after every migration step (section 8).
4. Do not add dependencies. Tests use stdlib `unittest`. `pytest` is not installed and is not added.

## 1. Summary

| # | Pattern | Main files touched | Benefit |
|---|---|---|---|
| 1 | Strategy (`LLMProvider`) | `rag_system.py`, `groq_llm.py`, new `rag/llm/` | One code path for Groq and template. No `if use_groq` in `RAGSystem`. A new LLM is one new class. |
| 2 | Pipeline | `rag_system.py`, new `rag/pipeline/` | `retrieve_relevant_documents` becomes three small testable stages. |
| 3 | Null Object | `rag/pipeline/`, `rag_system.py` | Removes `if self.reranker:` and the `if not use_groq` early-return in expansion. |
| 4 | Factory | `groq_llm.py`, new `rag/llm/factory.py` | `create_llm_provider(name, config)` is the single place that decides which provider to build, and it never raises. |
| 5 | Cached loader (Singleton) | `vector_embeddings.py`, `rag_system.py`, new `rag/models.py` | `SentenceTransformer` and `CrossEncoder` load once per process. Streamlit re-init stops reloading them. |
| 6 | Observer | `scraper.py`, `vector_embeddings.py`, new `rag/events.py`, `rag/indexing.py` | The scraper announces `PageEvent`s. An `IndexUpdater` re-embeds changed pages through the existing manifest. |

Prerequisite (P0, section 7.0): `update_document` is currently broken for already-indexed files (a FAISS HNSW limitation). The Observer pattern cannot work end to end until that is resolved.

## 2. Target file layout

New code lives in a package `rag/`. The old top-level modules stay as thin compatibility shims, so `from rag_system import RAGSystem` keeps working.

```
FinalYearProject/
├── main.py                      # unchanged (imports still valid)
├── streamlit_app.py             # unchanged
├── setup_groq.py                # unchanged
├── config.py                    # unchanged (Config class stays)
├── scraper.py                   # + event publishing (step 9)
├── vector_embeddings.py         # model via registry (step 6); search/update API unchanged
├── groq_llm.py                  # GroqLLMService + create_groq_service stay (shim, step 3)
├── rag_system.py                # RAGSystem facade, same public API (steps 2-5)
├── rag/
│   ├── __init__.py
│   ├── models.py                # ModelRegistry (pattern 5)
│   ├── events.py                # PageEvent, EventBus (pattern 6)
│   ├── indexing.py              # IndexUpdater (pattern 6)
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py              # LLMProvider (ABC)
│   │   ├── groq_provider.py     # GroqProvider (wraps GroqLLMService)
│   │   ├── template_provider.py # TemplateProvider (moved from rag_system.py:225-248)
│   │   └── factory.py           # create_llm_provider
│   └── pipeline/
│       ├── __init__.py
│       ├── base.py              # PipelineContext, Stage (ABC), Pipeline
│       ├── expander.py          # QueryExpander, LLMQueryExpander, NoOpQueryExpander
│       ├── retriever.py         # Retriever
│       └── reranker.py          # Reranker, CrossEncoderReranker, NoOpReranker
└── tests/
    ├── __init__.py
    ├── fakes.py                 # FakeLLMProvider, FakeRetriever, FakeReranker, FakeEmbeddingSystem
    ├── test_llm_providers.py
    ├── test_pipeline.py
    ├── test_null_objects.py
    ├── test_factory.py
    ├── test_model_registry.py
    ├── test_events.py
    ├── test_incremental_update_e2e.py
    ├── test_golden_parity.py
    └── golden/
        ├── capture_baseline.py  # run on the pre-refactor commit (step 0)
        ├── queries.json
        └── baseline.json        # generated artifact, committed
```

Run tests with `python -m unittest discover -s tests -v`.

---

## 3. Pattern 1: Strategy (`LLMProvider`)

### 3.1 Why it fits (current code replaced)

| Location | What it does today |
|---|---|
| `rag_system.py:27-60` (`__init__`, Groq block at 48-60) | Creates `self.groq_service`, flips `self.use_groq` to `False` in two places on failure. |
| `rag_system.py:76-105` `generate_query_variations`, guard at line 81 | `if not (self.use_groq and self.groq_service): return [query]`. |
| `rag_system.py:202-248` `generate_response` | Groq branch (218-223) and an inline template fallback (225-248). |
| `rag_system.py:313-325` `get_system_stats` | `groq_enabled`, `groq_model`, `groq_available` derive from the flag and service. |
| `rag_system.py:341-344` `interactive_mode` | Prints the provider banner from the same flags. |
| `rag_system.py:388-399` `main` | Calls `Config.validate_groq_config()` and passes `use_groq`. |

Two interchangeable behaviours ("ask an LLM" and "assemble a template answer") are selected by flags that are checked in several places.

### 3.2 New classes and interfaces

```python
# rag/llm/base.py
from abc import ABC, abstractmethod
from typing import Any, Dict, List

class LLMProvider(ABC):
    name: str                      # "groq" | "template" | ...
    model: str | None              # None for template

    @abstractmethod
    def generate_answer(self, query: str, context: str, max_tokens: int) -> str: ...

    @abstractmethod
    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        """Return [query, *variations], deduplicated, original first,
        at most variation_count + 1 items. Must not raise."""

    @property
    @abstractmethod
    def is_llm_backed(self) -> bool: ...    # True for Groq, False for template

    def info(self) -> Dict[str, Any]:
        return {"name": self.name, "model": self.model, "llm_backed": self.is_llm_backed}
```

```python
# rag/llm/groq_provider.py
class GroqProvider(LLMProvider):
    name = "groq"
    def __init__(self, service: "GroqLLMService") -> None: ...
    def generate_answer(self, query: str, context: str, max_tokens: int) -> str:
        # = service.generate_rag_response(query, context, max_tokens)
        # on exception: fall back to TemplateProvider().generate_answer(...)
        # (preserves rag_system.py:218-223 -> 225 behavior)
    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        # = body of rag_system.py:83-105, prompt text copied verbatim,
        #   generate_response(prompt, max_tokens=128, temperature=0.7)
        # on exception: return [query]
    is_llm_backed = True
```

```python
# rag/llm/template_provider.py
class TemplateProvider(LLMProvider):
    name = "template"; model = None; is_llm_backed = False
    def generate_answer(self, query: str, context: str, max_tokens: int) -> str:
        # = body of rag_system.py:225-248, verbatim, including
        #   the "• " bullets, top-3 limit and the 20-char minimum.
    def expand_query(self, query: str, variation_count: int = 3) -> List[str]:
        return [query]
```

`RAGSystem.generate_response` keeps the empty-context guard at lines 214-216 (`"No relevant information found"` returns the "I couldn't find..." message). That is a policy of the facade, not of a provider. After the change it reads:

```python
def generate_response(self, query: str, context: str) -> str:
    if "No relevant information found" in context:
        return "I couldn't find specific information about ..."   # unchanged text
    return self.llm.generate_answer(query, context, Config.MAX_RESPONSE_TOKENS)
```

### 3.3 What stays unchanged

- `RAGSystem(vector_store_path="vector_store", use_groq=True, groq_model=None)` signature.
- `self.use_groq`, `self.groq_service` and `self.reranker` remain readable as properties (compat, section 9) because `get_system_stats` and external code read them.
- The Groq prompt strings in `groq_llm.py:92-109` and `rag_system.py:86-90` are not edited.
- The temperature and token values: expansion 0.7 / 128 tokens, answer 0.3 / `Config.MAX_RESPONSE_TOKENS`.

### 3.4 Risks and edge cases

- Missing key: the factory (pattern 4) returns `TemplateProvider`. The stats must still report `groq_enabled=False, groq_available=False`.
- Groq call fails at answer time: today `GroqLLMService.generate_rag_response` swallows the error and returns an apology string (`groq_llm.py:112-115`). The `except` at `rag_system.py:219-223` is therefore effectively dead code. Preserve the observable behavior (apology string returned, no template fallback). Do not "fix" it in this refactor (see section 12, smell S3).
- `expand_query` today runs only when `use_groq and groq_service`. With `TemplateProvider` it returns `[query]`, which is the same observable result.
- Dedupe order and the `variation_count + 1` cap (`rag_system.py:97-103`) must be copied exactly.

---

## 4. Pattern 2: Pipeline (chain of stages)

### 4.1 Why it fits (current code replaced)

`RAGSystem.retrieve_relevant_documents` (`rag_system.py:107-166`) runs three phases in one method:

| Lines | Phase |
|---|---|
| 112-114 | Query expansion (`generate_query_variations`). |
| 115-131 | Per-query FAISS search with `initial_k = max(20, k*2)`, merged by chunk id keeping the highest `similarity_score`. |
| 133-166 | Cross-encoder rerank, score copy into `similarity_score`, slice to `k`. |

### 4.2 New classes and interfaces

```python
# rag/pipeline/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List

@dataclass
class PipelineContext:
    query: str
    k: int
    queries: List[str] = field(default_factory=list)       # set by expander
    candidates: List[Dict] = field(default_factory=list)   # set by retriever, reordered by reranker
    results: List[Dict] = field(default_factory=list)      # final top-k

class Stage(ABC):
    @abstractmethod
    def process(self, ctx: PipelineContext) -> PipelineContext: ...

class Pipeline:
    def __init__(self, stages: List[Stage]) -> None: ...
    def run(self, ctx: PipelineContext) -> PipelineContext:
        for stage in self.stages:
            ctx = stage.process(ctx)
        return ctx
```

```python
# rag/pipeline/expander.py
class QueryExpander(Stage):                    # interface marker (still abstract)
class LLMQueryExpander(QueryExpander):
    def __init__(self, llm: LLMProvider, variation_count: int = 3) -> None: ...
    def process(self, ctx): ctx.queries = self.llm.expand_query(ctx.query, self.variation_count); return ctx
class NoOpQueryExpander(QueryExpander):
    def process(self, ctx): ctx.queries = [ctx.query]; return ctx
```

```python
# rag/pipeline/retriever.py
class Retriever(Stage):
    def __init__(self, embedding_system: "VectorEmbeddingSystem") -> None: ...
    def process(self, ctx):
        initial_k = max(20, ctx.k * 2)
        # body of rag_system.py:117-131 (aggregate by chunk id, keep best similarity_score,
        # set result['matched_query'], set result['id'] = hash(chunk_text or query) when id is None)
        ctx.candidates = list(aggregated.values()); ctx.results = ctx.candidates[:ctx.k]; return ctx
```

```python
# rag/pipeline/reranker.py
class Reranker(Stage):                         # interface marker
class CrossEncoderReranker(Reranker):
    def __init__(self, model: "CrossEncoder") -> None: ...
    def process(self, ctx):
        # body of rag_system.py:142-165:
        # pairs=(ORIGINAL ctx.query, chunk_text); set rerank_score; sort desc;
        # top-k; copy rerank_score into similarity_score.
        # On exception: log warning, ctx.results = ctx.candidates[:ctx.k] (unreranked)
class NoOpReranker(Reranker):
    def process(self, ctx): ctx.results = ctx.candidates[:ctx.k]; return ctx
```

`RAGSystem.retrieve_relevant_documents(query, k=5) -> List[Dict]` becomes:

```python
ctx = self.pipeline.run(PipelineContext(query=query, k=k))
return ctx.results
```

with `self.pipeline = Pipeline([expander, Retriever(self.embedding_system), reranker])`.

### 4.3 What stays unchanged

- `retrieve_relevant_documents(query, k)` signature and return shape (list of dicts with `id, url, title, chunk_text, source_file, similarity_score, matched_query`, plus `rerank_score` when reranked).
- Logging messages are kept where possible: `Searching for:`, `Found 0 chunks.`, `Reranking N candidates...`, `Found N reranked results.`, `Found N results (no reranking).`
- The reranker scores `(original query, chunk)`, not the expanded query (`rag_system.py:142`).

### 4.4 Risks and edge cases

- Empty candidates: today it returns `[]` before reranking (`rag_system.py:133-135`). `Retriever` must leave `candidates=[]`, and both rerankers must be no-ops on empty input. Do not call `predict([])`.
- `hash(...)` fallback for missing ids (`rag_system.py:122-124`) is not stable across processes. Copy it as is (smell S6).
- The `similarity_score` overwrite after reranking (`rag_system.py:159-160`) is part of the output contract. `answer_query` reads `rerank_score` first, but `format_context` also reads `score`. Keep it.
- Dict mutation: stages mutate the dicts that `VectorEmbeddingSystem.search` returns (they are copies via `metadata.copy()`, `vector_embeddings.py:300`). Do not mutate `embedding_system.metadata`.
- `rerank_score` is a `numpy.float32`. Do not convert it to a Python float here, or the golden comparison will see type differences. Compare with a tolerance (section 11).

---

## 5. Pattern 3: Null Object

### 5.1 Why it fits (current code replaced)

| Location | Null check removed |
|---|---|
| `rag_system.py:140` `if self.reranker:` | Replaced by `NoOpReranker`. |
| `rag_system.py:61-72` (`RERANKER_AVAILABLE`, the `try`/`except` that leaves `self.reranker = None`) | The factory returns `NoOpReranker` instead of `None`. |
| `rag_system.py:81` `if not (use_groq and groq_service)` | `NoOpQueryExpander` (or `TemplateProvider.expand_query`). |
| `rag_system.py:322` `reranker_enabled: self.reranker is not None` and `:346` banner | Replaced by `stage.enabled`. |

### 5.2 Design

Add a read-only attribute to the stage interfaces:

```python
class Reranker(Stage):
    enabled: bool          # CrossEncoderReranker -> True, NoOpReranker -> False
class QueryExpander(Stage):
    enabled: bool          # LLMQueryExpander -> True, NoOpQueryExpander -> False
```

`get_system_stats()["reranker_enabled"]` becomes `self._reranker.enabled`. The `interactive_mode` banner reads the same property.

Selection (in `RAGSystem.__init__`, replacing lines 61-72):

```python
model = ModelRegistry.get_cross_encoder()          # Optional[CrossEncoder]; None if unavailable
self._reranker = CrossEncoderReranker(model) if model else NoOpReranker()
self._expander = LLMQueryExpander(self.llm) if self.llm.is_llm_backed else NoOpQueryExpander()
```

### 5.3 What stays unchanged

- Warnings logged when the reranker cannot load: `"sentence-transformers not installed. Reranking will be disabled."` and `"Could not load reranker model: ..."`. These now log inside `ModelRegistry.get_cross_encoder`.
- `self.reranker` stays readable. It returns the `CrossEncoder` or `None` (compat property), so older code that tests `rag.reranker` keeps working.

### 5.4 Risks and edge cases

- The `NoOpReranker` result must equal today's no-reranker path: `results[:k]` in retriever order, with `similarity_score` untouched and no `rerank_score` key. `answer_query` derives `score_type` from the presence of `rerank_score` (`rag_system.py:296-297`), so adding a `rerank_score` key in the no-op path would change output. A test must assert the key is absent.
- Two independent "enabled" signals (LLM-backed and reranker-backed) must not be conflated. Stats keep both.

---

## 6. Pattern 4: Factory

### 6.1 Why it fits (current code replaced)

- `groq_llm.py:147-162` `create_groq_service(api_key, model)` returns `Optional[GroqLLMService]` and swallows errors.
- `rag_system.py:48-60` interprets `None` and exceptions by hand.
- `rag_system.py:388-399` and `streamlit_app.py:63-69` call `Config.validate_groq_config()` to pick `use_groq`.

### 6.2 New interface

```python
# rag/llm/factory.py
from typing import Optional, Type
from config import Config

def create_llm_provider(name: str = "groq",
                        config: type[Config] = Config,
                        model: Optional[str] = None) -> LLMProvider:
    """name in {"groq", "template", "auto"}.
    "groq"     -> GroqProvider if SDK present AND config.GROQ_API_KEY set AND client builds;
                  otherwise logs a warning and returns TemplateProvider().
    "template" -> TemplateProvider().
    "auto"     -> "groq" if config.GROQ_API_KEY else "template".
    Never raises. Unknown name -> ValueError (programmer error, the only exception)."""

def register_provider(name: str, builder: Callable[[type[Config], Optional[str]], LLMProvider]) -> None: ...
```

A registry dict (`_BUILDERS`) maps names to builders, so adding a provider needs no edit to the factory body.

`RAGSystem.__init__`:

```python
name = "groq" if use_groq else "template"
self.llm = create_llm_provider(name, Config, model=groq_model or Config.GROQ_MODEL)
```

### 6.3 What stays unchanged

- `groq_llm.create_groq_service(api_key=None, model="llama-3.1-8b-instant") -> Optional[GroqLLMService]`. It stays as is. `groq_llm.py:main()` and any external caller still use it, and the `GroqProvider` builder calls it internally.
- `Config.validate_groq_config()` keeps its printed guidance and its mutation of `Config.GROQ_MODEL`. `RAGSystem.main()` and `streamlit_app.initialize_rag_system()` still call it.

### 6.4 Risks and edge cases

- Today a missing key results in `RAGSystem.use_groq=False` plus a logged warning. The factory must produce the same final state. The `use_groq` property reads `self.llm.is_llm_backed`.
- Invalid model names: `Config.validate_groq_config` resets them to the default. The factory does not re-validate. Leave that to the caller as today.
- The Groq SDK import prints to stdout at import time (`groq_llm.py:17`). Leave it (smell S9).

---

## 7. Pattern 5: Cached loader (Singleton)

### 7.1 Why it fits (current code replaced)

- `vector_embeddings.py:38-44`: `SentenceTransformer(model_name)` in every `VectorEmbeddingSystem.__init__`.
- `rag_system.py:62-72`: `CrossEncoder(...)` in every `RAGSystem.__init__`.
- `streamlit_app.py:63-79` builds a new `RAGSystem` on every "Initialize System" click, which reloads both models.
- `main.py:run_update` and `main.py stats` each construct a `VectorEmbeddingSystem` and load the model even for `stats`.

### 7.2 New class

```python
# rag/models.py
import threading
from typing import Dict, Optional

class ModelRegistry:
    """Process-wide cache keyed by model name. Thread-safe. Not a classic Singleton:
    a module-level registry with a lock, so tests can call clear()."""
    _lock = threading.Lock()
    _sentence_transformers: Dict[str, "SentenceTransformer"] = {}
    _cross_encoders: Dict[str, "CrossEncoder"] = {}
    _failed: set[str] = set()                      # do not retry a failed load every call

    @classmethod
    def get_sentence_transformer(cls, name: str) -> Optional["SentenceTransformer"]: ...
    @classmethod
    def get_cross_encoder(cls, name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> Optional["CrossEncoder"]: ...
    @classmethod
    def clear(cls) -> None: ...                    # tests only
```

Both getters import lazily and return `None` (log a warning) if the package is missing or the load fails. `VectorEmbeddingSystem.__init__` becomes:

```python
self.model = ModelRegistry.get_sentence_transformer(model_name)
self.dimension = self.model.get_sentence_embedding_dimension() if self.model else 768
```

### 7.3 What stays unchanged

- `VectorEmbeddingSystem(model_name="all-MiniLM-L6-v2", chunk_size=120, chunk_overlap=15)` signature and attributes (`.model`, `.dimension`, `.index`, `.metadata`, `.manifest`, `.next_chunk_id`).
- The `SENTENCE_TRANSFORMERS_AVAILABLE` and `RERANKER_AVAILABLE` module constants stay defined, because other code may import them.

### 7.4 Risks and edge cases

- Shared mutable model: `encode` and `predict` are read-only, so sharing is safe. Do not share FAISS indexes. Each `VectorEmbeddingSystem` keeps its own index.
- Thread safety: Streamlit runs scripts in threads. Use the lock around the load, double-checked.
- Failure caching: a failed load should log once and not be retried per query. `clear()` resets it.
- Tests must never download models. Use fakes (section 10). The registry takes injected loader callables in tests (`ModelRegistry._loader_override`).

---

## 8. Pattern 6: Observer (scraper -> index updater)

### 8.1 Why it fits (current code)

- `scraper.py:136-159` `save_extracted_text` overwrites `extracted_text/*.txt` with no record of whether the page is new or changed.
- `scraper.py:161-247` `crawl` appends to `self.scraped_pages` (around 213-222) and never notifies anything.
- `vector_embeddings.py:172-225` `update_document(source_file_path)` and `manifest.json` already support per-file re-embedding, but the only trigger is a manual `python main.py update <file>` (`main.py:11-37`).

### 8.2 New classes and interfaces

```python
# rag/events.py
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List

class PageEventKind(str, Enum):
    ADDED = "added"
    CHANGED = "changed"

@dataclass(frozen=True)
class PageEvent:
    kind: PageEventKind
    url: str
    text_file: str          # path as written by the scraper, e.g. "extracted_text/_fee-structure_.txt"
    content_hash: str       # sha256 of the file bytes written

Subscriber = Callable[[PageEvent], None]

class EventBus:
    def subscribe(self, handler: Subscriber) -> Callable[[], None]: ...   # returns unsubscribe()
    def publish(self, event: PageEvent) -> None:
        # calls handlers in subscription order; a handler exception is logged and
        # does NOT stop the crawl or the remaining handlers
```

```python
# rag/indexing.py
class IndexUpdater:
    def __init__(self, embedding_system: "VectorEmbeddingSystem", batch: bool = True) -> None: ...
    def on_page_event(self, event: PageEvent) -> None:
        # normalise path with str(Path(event.text_file)) (see 8.4), queue it
    def flush(self) -> int:
        # for each queued path: embedding_system.update_document(path, save=False)
        # then one save_vector_store(); returns number of files updated
    def attach(self, bus: EventBus) -> None: ...                           # bus.subscribe(self.on_page_event)
```

Scraper changes (`scraper.py`):

```python
class NITKKRScraper:
    def __init__(self, base_url=..., max_depth=2, delay=1, event_bus: Optional[EventBus] = None): ...
    def save_extracted_text(self, text_data: dict) -> str:       # same return value
        # compute bytes to write; if file exists and sha256 equal -> no event
        # elif file exists -> publish CHANGED; else -> publish ADDED
```

`vector_embeddings.VectorEmbeddingSystem.update_document(self, source_file_path: str, save: bool = True) -> bool`. The only change is the new optional `save` parameter (default `True` keeps `main.py:run_update` identical).

`scraper.main()` wires it only when asked: `python main.py scrape` stays scrape-only (current behavior). Add an opt-in flag `python main.py scrape --update-index`, which loads the store, attaches an `IndexUpdater`, and calls `flush()` after the crawl. The default is off, so the CLI does not change.

### 8.3 What stays unchanged

- `NITKKRScraper()` constructor defaults, `crawl`, `get_crawl_summary`, `save_crawl_summary`, the on-disk file naming and the file header format (`URL:`, `Title:`, `Description:`, `Word Count:`, separator).
- `main.py update <file>` behaviour and exit codes.
- `manifest.json` schema (`{source_file: [chunk_id, ...]}`).

### 8.4 Risks and edge cases

- Manifest key consistency: `generate_embeddings` keys the manifest by `str(file_path)` from `Path.glob`, which on Windows is `extracted_text\name.txt`. The scraper writes `extracted_text/name.txt`. `update_document` keys by `str(Path(path))`, which normalises on Windows, but only if the input goes through `Path`. `IndexUpdater` must always normalise through `Path` before calling, or a re-embedded page leaves the old chunks behind and creates duplicates. Test on Windows (the project's platform).
- Existing manifest was built on one OS and read on another: out of scope, but note it in the test comments.
- `update_document` removes old chunks before it validates the new file loads (`vector_embeddings.py:181-197`). A parse failure leaves the index without the page. The spec does not fix this (smell S5), but the `IndexUpdater` must catch `False` returns and log them.
- No-change pages produce no event (hash compare), so a re-crawl does not re-embed 1,486 pages.
- Pages that disappear from the site are not handled (no `REMOVED` event). Out of scope.
- Saving the store once per `flush()` instead of per file is a performance change only. Final on-disk state must be identical.
- Handler failures must not abort the crawl, which `EventBus.publish` guarantees.

### 8.5 P0 prerequisite: FAISS `remove_ids` is not supported by HNSW

`update_document` calls `self.index.remove_ids(...)` (`vector_embeddings.py:181-184`) on `IndexIDMap(IndexHNSWFlat)`. I ran this against the installed `faiss-cpu 1.12.0`:

```
IndexIDMap(IndexHNSWFlat(8, 32)).remove_ids(...)
-> RuntimeError: ... Index.cpp:49: remove_ids not implemented for this
```

So re-embedding any file that is already in the manifest raises, and `main.py update` returns "Unexpected error" for it. First-time additions (no old ids) work. The Observer's `CHANGED` path therefore cannot work today.

This spec does not decide the fix, but the implementer must pick one before step 9 and record the choice here:

- **Option A (smallest diff):** build the index as `IndexIDMap(IndexFlatL2)`. The index holds 9,736 chunks, so brute-force search is fast enough. Needs a one-time `embed` rebuild.
- **Option B:** soft-delete. Leave stale vectors in the index and drop them in `search()` when their id is missing from `self.metadata` (the existing `if not metadata: continue` at `vector_embeddings.py:297-298` already does this). Never call `remove_ids`. Compact on the next full `embed`.

Recommendation: Option B. It is a few lines, needs no rebuild, and keeps the HNSW speed. It does not change search results. Stale rows only cost some extra candidates, so `search()` should over-fetch (for example `k * 2`) when many deletions have accumulated. Mark this step as a separate commit.

---

## 9. Public API that must not change

| Name | Used by |
|---|---|
| `scraper.main()` (and `NITKKRScraper` defaults) | `main.py scrape/full` |
| `vector_embeddings.main()`, `VectorEmbeddingSystem()`, `.load_vector_store()`, `.update_document(path)`, `.get_stats()` | `main.py embed/update/stats` |
| `rag_system.main()` | `main.py rag/full` |
| `RAGSystem(use_groq=..., vector_store_path=..., groq_model=...)`; `.answer_query(query, k=10)`; `.get_system_stats()` (keys: `total_chunks, unique_documents, total_words, average_chunk_length, next_chunk_id, model_name, embedding_dimension, groq_enabled, groq_model, groq_available, reranker_enabled`); `.interactive_mode()` | `streamlit_app.py`, CLI |
| `answer_query` return dict: `query, response, sources[{title,url,score,score_type,content_preview}], num_sources` | `streamlit_app.py` |
| `RAGSystem.retrieve_relevant_documents`, `.format_context`, `.generate_response`, `.generate_query_variations` | kept as methods (the last delegates to `self._expander`/`self.llm`) |
| `Config.*`, `Config.validate_groq_config()`, `Config.get_model_info()` | `rag_system.main`, `streamlit_app`, `setup_groq.py` |
| `groq_llm.GroqLLMService`, `groq_llm.create_groq_service` | `groq_llm.main`, external |

`main.py` and `streamlit_app.py` require **zero edits** at the end of the migration. Only the opt-in `--update-index` flag touches `main.py` (an additive argparse change, step 9).

---

## 10. Migration order

Each step ends with: `python -m unittest discover -s tests` green, `python main.py stats` works, `python main.py rag` answers a query, and the Streamlit "Initialize System" path works (start with `streamlit run streamlit_app.py` and run one query).

| Step | Change | App still works because |
|---|---|---|
| 0 | **Baseline capture.** Add `tests/golden/queries.json` and `capture_baseline.py`. Run it on `af358df`. Commit `baseline.json`. Add `tests/fakes.py` and an empty `tests/__init__.py`. | No production code changes. |
| 1 | Create `rag/` package and the `rag/models.py` registry. Not used yet. Unit-test it. | Nothing imports it. |
| 2 | Wire `ModelRegistry` into `VectorEmbeddingSystem.__init__` and the `CrossEncoder` load in `RAGSystem.__init__`. | Same objects, loaded once. Parity test must pass. |
| 3 | Add `rag/llm/*` (base, groq, template, factory). `groq_llm.py` unchanged. Unit-test providers and factory with fakes. | `RAGSystem` does not use them yet. |
| 4 | `RAGSystem` uses `self.llm` for `generate_response` and `generate_query_variations`. Add compat properties `use_groq`, `groq_service`. Keep `groq_enabled` and friends in stats. | Behaviour is identical. Parity test must pass. |
| 5 | Add `rag/pipeline/*`. `retrieve_relevant_documents` runs the pipeline. Replace `if self.reranker` with `NoOpReranker`. Keep `self.reranker` as a compat property. | Parity test must pass in both modes (Groq off, reranker on and off). |
| 6 | Replace the `use_groq` and `reranker is not None` checks in `get_system_stats` and `interactive_mode` with `llm.is_llm_backed` and `stage.enabled`. | Stats keys unchanged. |
| 7 | Add `update_document(..., save=True)`. Add `rag/events.py`, `rag/indexing.py` (unused). Unit-test the bus. | Default call identical to before. |
| 8 | **P0 fix commit** for `remove_ids` (section 8.5), with its own test. | `main.py update` now works for existing files. |
| 9 | `NITKKRScraper(event_bus=None)` publishes events. Add the opt-in `scrape --update-index` flag. Add the E2E test. | Default scrape path publishes to no one. |
| 10 | Cleanup: remove dead code from `rag_system.py` (inlined template block, `use_groq` branches). Update `README.md`, `SETUP.md`, `WORKFLOW.md` for the new layout. | Parity test must pass. |

Rule: if the golden parity test fails at any step, stop and fix before moving on.

---

## 11. Tests

All under `tests/`, stdlib `unittest`, no network, no model downloads.

### 11.1 Fakes (`tests/fakes.py`)

```python
class FakeLLMProvider(LLMProvider):        # records calls; returns canned answer and variations; can raise
class FakeEmbeddingSystem:                 # .search(q, k) -> canned list of dicts; .metadata truthy; .get_stats()
class FakeRetriever(Stage)                 # sets ctx.candidates from a dict
class FakeReranker(Stage)                  # scores by a given function, sets rerank_score
class FakeCrossEncoder:                    # .predict(pairs) -> list of floats by a rule
```

### 11.2 Unit tests

- `test_llm_providers.py`
  - `TemplateProvider.generate_answer` output equals the pre-refactor template for a fixed context (copy the expected string from the baseline).
  - `TemplateProvider.expand_query("x") == ["x"]`.
  - `GroqProvider.expand_query` with a fake service: dedupes, puts the original first, caps at `variation_count + 1`, and returns `[query]` when the service raises.
  - `GroqProvider.generate_answer` calls the service with `max_tokens` and `temperature` semantics intact.
- `test_factory.py`
  - No key: `create_llm_provider("groq")` returns `TemplateProvider`, and does not raise.
  - Key and a patched `create_groq_service`: returns `GroqProvider`.
  - `"auto"` picks by key. Unknown name raises `ValueError`. `register_provider` makes a custom name resolvable.
- `test_pipeline.py`
  - Stage order: expander, retriever, reranker (assert via a recording fake).
  - Merge by chunk id keeps the highest `similarity_score` and sets `matched_query`.
  - `initial_k == max(20, 2k)` is passed to `search`.
  - Empty results: `[]`, and `predict` is not called.
  - Reranker exception: falls back to unreranked top-k.
- `test_null_objects.py`
  - `NoOpReranker` returns candidates in order, truncated to k, **without** a `rerank_score` key.
  - `NoOpQueryExpander` gives `[query]`.
  - `RAGSystem` with fake dependencies reports `reranker_enabled False` and `groq_enabled False`.
- `test_model_registry.py`
  - Loader called once for repeated `get_*` calls (counter), also from 8 threads.
  - Failed load is logged once and not retried. `clear()` resets.
- `test_events.py`
  - `publish` calls handlers in order. A raising handler does not stop the others. `unsubscribe` works.
  - Scraper `save_extracted_text` against a temp dir: new file gives `ADDED`, identical rewrite gives no event, different content gives `CHANGED`.

### 11.3 End-to-end incremental update through the Observer (`test_incremental_update_e2e.py`)

Runs in a temp working directory (`os.chdir`) with a fake encoder (deterministic vectors from a hash of the text) injected via the registry, so no model is downloaded and the search is reproducible.

1. Write two small files into `extracted_text/` (`a.txt`, `b.txt`) in the scraper format. Build the index with `generate_embeddings` and `save_vector_store`.
2. Create `EventBus`, `IndexUpdater(embedding_system)`, `attach(bus)`, and a `NITKKRScraper(event_bus=bus)`.
3. Call `scraper.save_extracted_text(...)` for `a.txt` with **new content** (CHANGED), a brand-new `c.txt` (ADDED), and `b.txt` unchanged (no event).
4. `updater.flush()`.
5. Assert: `manifest["extracted_text\\a.txt"]` (normalised key) has new chunk ids and none of the old ones. Old chunk ids are gone from `metadata`. `c.txt` is in the manifest. `b.txt` chunk ids are unchanged. `next_chunk_id` increased. The saved `metadata.json`, `manifest.json` and `model_info.json` match memory. Searching for text unique to the new `a.txt` content returns `a.txt` chunks, and searching for the old content does not return stale `a.txt` chunks.
6. Reload with `load_vector_store()` into a fresh object and repeat the search assertions (persistence).

This test fails today at step 3 because of the P0 `remove_ids` bug, and goes green after step 8.

### 11.4 Golden parity (`test_golden_parity.py`)

Skipped automatically when `vector_store/nitkkr_index.faiss` or `tests/golden/baseline.json` is missing. It loads the real index, so run it locally, not in a clean checkout.

---

## 12. Acceptance criteria

`tests/golden/capture_baseline.py` runs on commit `af358df` (before any change) and writes `tests/golden/baseline.json`, containing for each query: the `answer_query(q, k=5)` result in two modes, plus the intermediate `retrieve_relevant_documents(q, 5)` list.

- **Mode A** `RAGSystem(use_groq=False)`, reranker loaded: fully deterministic (HNSW search is deterministic for a fixed index and `efSearch`).
- **Mode B** `RAGSystem(use_groq=False)` with the reranker forced off (set `reranker=None` in the baseline script, `NoOpReranker` after).
- **Mode C (Groq on, recorded): not captured at baseline.** The key in `.env` is rejected by Groq (HTTP 401), so a Mode C baseline would only contain fallback text. Capture it after a valid key is set (`capture_baseline.py` records it automatically when `GROQ_API_KEY` works).
  Original description: Groq is non-deterministic (temperature 0.7 for expansion, 0.3 for answers). The capture script records the expansion list and the final answer text per query. The parity test replays the recorded expansions through `FakeLLMProvider` and compares only the retrieval results and the formatted context. The answer text is **not** compared. It is checked only for being non-empty and for containing the expected fact (below).

### The 5 sample queries (drawn from the scraped data)

| # | Query | Source file | Expected evidence in top-5 sources / answer |
|---|---|---|---|
| 1 | What is the fee structure for B.Tech 2025-29? | `extracted_text/_fee-structure_.txt` | a source URL `https://nitkkr.ac.in/fee-structure/` |
| 2 | What are the placement statistics for the 2024-25 academic session? | `extracted_text/_placement-statistics_.txt` | a source URL `https://nitkkr.ac.in/placement-statistics/` |
| 3 | What is the NIRF 2025 engineering rank of NIT Kurukshetra? | `extracted_text/_nirf_.txt` | a chunk mentioning "ranked 85st in the engineering category"; URL `https://nitkkr.ac.in/nirf/` |
| 4 | When did the Computer Engineering department start the B.Tech programme and what was the initial intake? | a Computer Engineering page (baseline top source: `https://nitkkr.ac.in/computer-engg/`) | a chunk mentioning "1987". Judge by text, not URL (in Mode B the top source is a PDF and the expected URL is absent). |
| 5 | When was the Central Library set up? | `extracted_text/_library_.txt` | a chunk mentioning "initially set up in 1965" |

The evidence column is from the files as scraped. If rescraping changes the files, regenerate the baseline and update this table together. A query whose evidence is not in the top 5 at baseline is a retrieval weakness, not a refactor regression. Record it and keep the same result after the refactor.

### Pass conditions

1. **Mode A and B**, for every query: `response` is byte-identical. `sources` has the same length and order. `title`, `url`, `score_type` and `content_preview` are equal. `score` is within `1e-6` absolute. `num_sources` matches.
2. **Retrieval list**: the ordered list of chunk `id` values from `retrieve_relevant_documents` is identical to the baseline for all five queries.
3. **Mode C**: with recorded expansions replayed, the ordered chunk ids and `format_context` output are identical to the baseline.
4. `get_system_stats()` has exactly the keys in section 9, and the same values as the baseline (`groq_enabled`/`groq_available` False without a key).
5. Missing-dependency behavior: with no `GROQ_API_KEY`, `RAGSystem` starts, logs the existing warning, and answers via the template. With the cross-encoder unavailable (patched loader returns `None`), it starts, `reranker_enabled` is False, and results match Mode B.
6. `python main.py stats`, `python main.py rag` (type one query, then `quit`), `python main.py update extracted_text/_library_.txt` (after step 8), and the Streamlit initialize-and-ask flow all work.
7. The model-load counter shows at most one `SentenceTransformer` load and one `CrossEncoder` load per process, even after clicking "Initialize System" twice in Streamlit.
8. No new entries in `requirements.txt`.

---

## 13. Out of scope

- No feature changes: no new retrieval logic, prompt wording, chunk sizes (120/15), models, `k` defaults, or scraper crawl rules (depth 2, 1 s delay, same-domain).
- No new third-party dependencies. `pytest`, `pydantic` models for events, async libraries and DI frameworks are all excluded. Tests use `unittest`.
- No changes to the on-disk formats: `extracted_text/*.txt` header, `vector_store/*` schema.
- No change to the Streamlit layout or the CLI commands (only the additive opt-in `scrape --update-index`).
- No fix for the smells in section 14, apart from the P0 `remove_ids` item that the Observer needs.
- No removal-event handling, no incremental crawling or `ETag` support, no concurrency in the scraper.
- No rebuild or commit of `vector_store/` artifacts beyond what step 8 Option A would require (not recommended).
- No documentation rewrite beyond the layout updates in step 10.

---

## 14. Bugs and code smells noticed (not fixed here)

Severity: **B** = bug, **S** = smell.

| ID | Sev | Location | Finding |
|---|---|---|---|
| B1 | B | `vector_embeddings.py:181-184` | `remove_ids` on `IndexIDMap(IndexHNSWFlat)` raises `RuntimeError` (verified with `faiss-cpu 1.12.0`). `update_document` fails for any file already in the manifest. See 8.5. |
| B2 | B | `vector_embeddings.py:114-119` | Without `sentence-transformers`, `_encode_text` returns random vectors. The index is built from noise, and `search()` returns `[]` anyway because `self.model` is `None` (`:282`). |
| B3 | B | `vector_embeddings.py:300-301` | `similarity_score = 1/(1+L2)` assumes L2 distance on unnormalised embeddings. The README says embeddings are normalised, but `encode` is not called with `normalize_embeddings=True`. Scores are not cosine similarities. |
| B4 | B | `.gitignore` | Saved as UTF-16 (NUL bytes), so git most likely ignores the `*.env` rule. `.env` shows as both staged-deleted and untracked. If it was ever committed, the Groq key may be in history. Rotate it if so. |
| B6 | B | `vector_embeddings.py:50,130` | `faiss.IndexHNSWFlat(dim, M=32)` raises `TypeError` on `faiss-cpu 1.12.0` (keyword `M` rejected), so `VectorEmbeddingSystem()` and therefore `RAGSystem` could not start. **Fixed in step 0a** by passing `32` positionally (identical behaviour), because no baseline can be captured otherwise. |
| B5 | B | `vector_embeddings.py:181-197` | `update_document` deletes old chunks before it confirms the new file parses, so a failure leaves the document missing from the index. It also does not reset the `manifest` entry on failure. |
| S1 | S | `rag_system.py:250` vs `config.py:24` | Default `k` is 10 in `answer_query`, 5 in `retrieve_relevant_documents`, and `Config.DEFAULT_RETRIEVAL_COUNT = 5` is unused. Streamlit passes 5. |
| S2 | S | `config.py:27-32` | `AVAILABLE_MODELS` lists models Groq may have retired. The README lists older `llama3-*` names. |
| S3 | S | `rag_system.py:218-223` | The `except` around `generate_rag_response` is dead code: `groq_llm.py:112-115` already catches and returns an apology string, so the template fallback never runs after an API failure. |
| S4 | S | `groq_llm.py:100-107` | Prompt instruction numbering skips item 2. |
| S5 | S | `rag_system.py:122-124` | `hash(chunk_text)` as a fallback id is not stable across processes (hash randomisation). |
| S6 | S | `rag_system.py:159-160` | Reranking overwrites `similarity_score` with the cross-encoder logit, so one field holds two different scales. |
| S7 | S | `rag_system.py:1-24` | `logging.basicConfig` and `warnings.filterwarnings("ignore")` at import time silence library warnings globally. |
| S8 | S | `vector_embeddings.py:276-304` | `search` mutates `index.hnsw.efSearch` on every call. It is also not guarded for indexes without `hnsw` (flat indexes skip it, which is fine). |
| S9 | S | `groq_llm.py:15-19` | `print` at import time when the SDK is missing, instead of logging. |
| S10 | S | `scraper.py:161-247` | Recursive crawl with `visited` as a set of raw URLs (trailing-slash and query variants count as different pages), single-threaded, `verify=False` (TLS verification disabled), and a Python recursion risk if depth is raised. `scraped_pages` is memory-only. |
| S11 | S | `scraper.py:55-87` | Only `nav/footer/header/script/style` are removed, so menu boilerplate ("Hostels Hostel Rules & Conducts ...") ends up in chunks. Many pages have only a few useful words (for example the academic calendar page has 26 words). |
| S12 | S | repo | About 7,500 generated files (`nitkkr_pages/`, `extracted_text/`, `__pycache__/`) are tracked in git. `requirements.txt` still lists `fastapi`/`uvicorn`. |
| S13 | S | `README.md`, `SETUP.md`, `WORKFLOW.md` | They document a React `frontend/` and a FastAPI `backend/api.py` that do not exist in the repo. |
| S14 | S | `rag_system.py:327-386` | `interactive_mode` calls `answer_query` with the default `k=10` but prints only the top 3 sources. |

---

## 15. Implementation notes (added after the work was done)

- Step 8 used **Option B** (soft-delete): `update_document` no longer calls `remove_ids`; `search()` over-fetches by `ntotal - len(metadata)` and skips vectors without metadata. Old vectors stay in the index until the next full `embed`.
- Step 0a (extra): `IndexHNSWFlat(dim, M=32)` -> `IndexHNSWFlat(dim, 32)` (bug B6).
- `ModelRegistry.get_sentence_transformer` returns `None` only when `sentence-transformers` is missing. Any other load error still propagates, as it did before the refactor (the spec draft said "returns None on any failure").
- Steps 4, 5 and 6 landed in one commit because they edit the same methods of `RAGSystem`; steps 7, 8 and 9 landed in one commit.
- Mode C (Groq on) was never captured: the key in `.env` returns HTTP 401.
- `RAGSystem.reranker` is a property with a setter (assigning `None` swaps in `NoOpReranker`), which `tests/golden/capture_baseline.py` relies on for Mode B.
- Run the tests with `python -m unittest discover -s tests -t .` (the `-t .` puts the project root on the import path).
- Not done / still open: everything in section 14 apart from B1 and B6; `.gitignore` is still UTF-16; `streamlit` is not installed in the dev environment, so the Streamlit UI was exercised through its underlying calls (`Config.validate_groq_config()` + `RAGSystem(...)` twice), not in a browser. `main.py` prints emoji and fails on cp1252 consoles unless `PYTHONIOENCODING=utf-8` is set (new smell S15).
