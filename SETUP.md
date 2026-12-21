# Setup Guide - NIT KKR RAG System

The project is a Python RAG assistant with a command-line interface and a Streamlit web UI.

## Prerequisites

- Python 3.10 or higher
- `pip install -r requirements.txt`
- Optional: a free Groq API key from https://console.groq.com/keys

## 1. Configure Groq (optional)

Without a key the system answers with a template built from the retrieved passages.

```bash
python setup_groq.py          # writes .env
# or create .env by hand:
GROQ_API_KEY=your_api_key_here
```

Never commit `.env`.

## 2. Prepare data (skip if `vector_store/` already exists)

```bash
python main.py scrape         # crawl nitkkr.ac.in -> nitkkr_pages/, extracted_text/
python main.py embed          # chunk + embed -> vector_store/
```

## 3. Run

```bash
python main.py rag                  # interactive terminal assistant
streamlit run streamlit_app.py      # web UI (click "Initialize System" in the sidebar)
python main.py stats                # index statistics
```

## 4. Keep the index fresh

```bash
python main.py scrape --update-index          # re-crawl and re-embed only new/changed pages
python main.py update extracted_text/_library_.txt   # re-embed a single file
```

Updates soft-delete old chunks (FAISS HNSW cannot remove vectors); a full `python main.py embed`
compacts the index.

## 5. Tests

```bash
python -m unittest discover -s tests -t . -v
```

`tests/test_golden_parity.py` compares real answers with `tests/golden/baseline.json` and is skipped when
`vector_store/` is missing. Regenerate the baseline with `python tests/golden/capture_baseline.py` only when
the data or the intended behaviour changes.

## Troubleshooting

- "Vector store not found": run `python main.py embed`.
- "GROQ_API_KEY not found" or HTTP 401 from Groq: check `.env`; the system falls back to template answers.
- First start is slow: the embedding model and the cross-encoder reranker are downloaded and loaded once.
- On Windows consoles, set `PYTHONIOENCODING=utf-8` if emoji output raises `UnicodeEncodeError`.
