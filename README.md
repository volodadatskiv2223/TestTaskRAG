# AI-powered Q&A Service (RAG) — FastAPI

This is a reference implementation for the test assignment:
- `POST /documents` to ingest documents (chunk + embed + store)
- `POST /ask` to retrieve top-k chunks and generate an answer

The project is dependency-light and works out of the box with a deterministic embedding + fallback answer generator.
If you provide `OPENAI_API_KEY`, it will call OpenAI Chat Completions to generate a higher-quality answer.

## Quickstart (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API will be available at:
- http://localhost:8000/docs (Swagger UI)
- http://localhost:8000/health

## Example usage

### 1) Ingest documents

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      "FastAPI is a modern, fast web framework for building APIs with Python.",
      {"id": "doc-1", "text": "RAG combines retrieval with generation to ground LLM answers in external knowledge."}
    ]
  }'
```

### 2) Ask a question

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

## OpenAI (optional)

Set environment variables before running:

```bash
export OPENAI_API_KEY="..."
export OPENAI_MODEL="gpt-4o-mini"
# optional:
export OPENAI_BASE_URL="https://api.openai.com"
```

Then start the server as usual.

## Docker

```bash
docker build -t rag-fastapi .
docker run -p 8000:8000 -e OPENAI_API_KEY="..." rag-fastapi
```

## Notes / Tradeoffs

- Embeddings: Uses a deterministic hashing-based embedding to avoid heavy dependencies.
  In a real system, replace `HashedEmbedding` with a proper embedding model and a persistent vector DB.
- Storage: In-memory store is intended for demo purposes; not persistent.
