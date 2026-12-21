# Implementation plan: design-pattern refactor (branch `implementing-design-patterns`)

Source: `.claude/spec/implementing-design-patterns-01/SPEC_DESIGN_PATTERNS.md`. Rule throughout: the app runs and the parity test passes after every step, and each step is its own commit.

1. Step 0, baseline: add `tests/__init__.py`, `tests/fakes.py`, `tests/golden/queries.json` (the 5 spec queries) and `capture_baseline.py`. Run it on `af358df` and commit `baseline.json`. No production code changes.
2. Step 1, `rag/models.py`: add `ModelRegistry` (locked cache, failed-load memo, `clear()`), with unit tests. Nothing imports it yet.
3. Step 2: wire the registry into `VectorEmbeddingSystem.__init__` and the CrossEncoder load in `RAGSystem`. Check the model loads once, including after a second Streamlit "Initialize System".
4. Step 3, `rag/llm/`: add `LLMProvider`, `GroqProvider`, `TemplateProvider` (template body moved verbatim) and `create_llm_provider` / `register_provider`. `groq_llm.py` is untouched. Unit tests use fakes.
5. Step 4: `RAGSystem` delegates `generate_response` and `generate_query_variations` to `self.llm`. Add the compat properties `use_groq`, `groq_service` and `reranker`. Keep the stats keys. Parity must pass in Mode A and Mode B.
6. Step 5, `rag/pipeline/`: add `PipelineContext`, `Stage`, `Pipeline`, the expander, `Retriever` and reranker classes, with the no-op variants. `retrieve_relevant_documents` runs the pipeline. A test must assert that the no-op path adds no `rerank_score` key.
7. Step 6: switch `get_system_stats` and `interactive_mode` to `llm.is_llm_backed` and `stage.enabled`. Dead branches stay until the cleanup step.
8. Step 7: add `update_document(path, save=True)`, `rag/events.py` (`PageEvent`, `EventBus`) and `rag/indexing.py` (`IndexUpdater`, paths normalised through `Path`). Unit-test the bus. Not wired in yet.
9. Step 8 (P0, separate commit): fix `remove_ids` failing on the HNSW index. I recommend soft-delete (Option B): stale ids are skipped in `search()` and no rebuild is needed. Add a test that re-embeds an already-indexed file. `main.py update` should then work.
10. Step 9: `NITKKRScraper(event_bus=None)` hashes content and publishes ADDED or CHANGED. Add the opt-in `main.py scrape --update-index`, which calls `flush()` after the crawl. Add the E2E incremental-update test (Windows path keys).
11. Step 10, cleanup: delete the inlined template and `use_groq` branches in `rag_system.py` and update README, SETUP and WORKFLOW to match the repo. Final full parity run, plus `main.py stats`, `rag`, `update` and the Streamlit flow.
12. Decisions I need from you: Option A or B for step 8, and whether the stale docs (README/SETUP/WORKFLOW mention a React/FastAPI app that isn't in the repo) are fixed in step 10 or left alone.
13. Not touched: the bugs and smells in spec section 14 (other than the `remove_ids` bug above), new dependencies, and any behavior changes.

## Status

All steps (0 to 10) implemented on branch `implementing-design-patterns`. See section 15 of the spec for deviations. 50 unit, end-to-end and golden-parity tests pass.
