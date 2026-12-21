# Architecture and Development Workflow

## Data flow

```
nitkkr.ac.in --scraper.py--> nitkkr_pages/ (HTML)  +  extracted_text/ (clean text)
                                   |  (Observer: PageEvent ADDED/CHANGED)
                                   v
extracted_text/ --vector_embeddings.py--> vector_store/ (FAISS + metadata + manifest)

question --> RAGSystem (rag_system.py)
   Pipeline: QueryExpander -> Retriever -> Reranker  (rag/pipeline/)
   LLMProvider: Groq or Template                      (rag/llm/)
   --> answer + sources    (main.py CLI / streamlit_app.py)
```

## Design patterns in use

- Strategy: `rag/llm/base.py` `LLMProvider` with `GroqProvider` and `TemplateProvider`.
- Factory: `rag/llm/factory.py` `create_llm_provider(name, config)`; never raises for a missing key, it falls back to the template provider.
- Pipeline: `rag/pipeline/` stages share `process(ctx)`; `RAGSystem.retrieve_relevant_documents` runs them in order.
- Null Object: `NoOpQueryExpander` and `NoOpReranker` replace "if enabled" checks; stages expose `.enabled`.
- Cached loader: `rag/models.py` `ModelRegistry` loads the SentenceTransformer and CrossEncoder once per process.
- Observer: `rag/events.py` `EventBus`; the scraper publishes `PageEvent`s and `rag/indexing.py` `IndexUpdater` re-embeds them through the manifest.

## Layout

```
main.py  scraper.py  vector_embeddings.py  rag_system.py  groq_llm.py  config.py
streamlit_app.py  setup_groq.py
rag/
  models.py  events.py  indexing.py
  llm/       base.py  groq_provider.py  template_provider.py  factory.py
  pipeline/  base.py  expander.py  retriever.py  reranker.py
tests/       unit tests, fakes.py, golden/ (baseline + capture script)
.claude/     spec/ and plan/ for the design-pattern refactor
```

## Workflow

1. Change code; run `python -m unittest discover -s tests -t .`.
2. If retrieval or answers are meant to change, regenerate `tests/golden/baseline.json`
   (`python tests/golden/capture_baseline.py`) in the same commit and explain why.
3. Public names used by `main.py` and `streamlit_app.py` (`RAGSystem`, `answer_query`, `get_system_stats`,
   `VectorEmbeddingSystem.update_document`, `scraper.main`) must keep their signatures.

## Known limitations

See `.claude/spec/implementing-design-patterns-01/SPEC_DESIGN_PATTERNS.md`, section 14, for open bugs and smells.
