<div align="center">

# graph-rag

**Knowledge-graph RAG next to vector search, with cited answers and a fair comparison between the two.**

[![CI](https://github.com/Junaidjameel773/graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Junaidjameel773/graph-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-3670A0?logo=python&logoColor=ffdd54)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Status](https://img.shields.io/badge/status-active%20development-orange)

</div>

Vector search finds passages that look like the question. It can struggle when the answer is spread over several documents that only share an entity. graph-rag uses a local LLM to extract entities and relations from your documents, stores them as a graph in SQLite next to the chunk embeddings, and retrieves from both. Every graph edge keeps a link to the chunk it came from, so graph answers can be cited like vector ones.

Whether the graph actually helps is a question to measure, not assume: the same questions will run through `vector`, `graph` and `hybrid` modes and be scored with [ragbench](https://github.com/Junaidjameel773/ragbench).

The project is at an early stage: documents can be ingested into the graph, but not searched yet. The tables below show what is planned.

## Features

| Feature | Status |
|---------|--------|
| FastAPI service with health endpoint | Done |
| Entity and relation extraction with a local LLM | Done |
| SQLite store for chunks, embeddings, entities and relations | Done |
| Document ingestion (Markdown and text) | Done |
| Vector retrieval baseline | Planned |
| Graph retrieval: entity linking and k-hop expansion | Planned |
| Hybrid retrieval with reciprocal rank fusion | Planned |
| Answers with inline citations and refusals | Planned |
| ragbench comparison: vector vs graph vs hybrid | Planned |
| Docker Compose setup with Ollama | Planned |

## Architecture

The target design:

```mermaid
flowchart LR
    D[Documents<br/>MD / TXT] -->|POST /documents| C[Chunker]
    C --> X[Extractor<br/>local LLM]
    C --> E[Embedder]
    X -->|entities, relations| S[(SQLite<br/>graph + chunks + vectors)]
    E -->|embeddings| S
    Q[Question] -->|POST /ask| V[Vector retrieval]
    Q --> G[Graph retrieval<br/>link entities, expand k hops]
    S --> V
    S --> G
    V --> F[Rank fusion]
    G --> F
    F --> L[Answer LLM]
    L --> A[Answer + citations]
    B[ragbench] -.->|/search, /ask| Q
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Junaidjameel773/graph-rag.git
cd graph-rag
uv sync
uv run uvicorn graph_rag.main:app --reload
```

Check it from another terminal:

```bash
curl http://localhost:8000/health
```

```json
{"status":"ok","version":"0.0.1"}
```

Interactive API docs are at http://localhost:8000/docs.

Ingesting documents needs an OpenAI-compatible server with a chat and an embedding model, such as Ollama:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
curl -F "file=@notes.md" http://localhost:8000/documents
```

The response reports how many chunks, entities and relations were stored, and how many chunks got no graph because extraction failed.

To see the graph a model extracts from a text file without storing it:

```bash
uv run python -m graph_rag.extract notes.txt
```

It prints the entities and relations as JSON.

## Configuration

Settings are environment variables, listed in [`.env.example`](.env.example). To load them from a file, copy it to `.env` and start the service with `uv run --env-file .env uvicorn graph_rag.main:app`. Blank values mean the default.

| Variable | Default | Description | Status |
|----------|---------|-------------|--------|
| `GRAPHRAG_LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible server for extraction, answers and embeddings | Done |
| `GRAPHRAG_LLM_API_KEY` | | Bearer token, if the server needs one | Done |
| `GRAPHRAG_LLM_MODEL` | `qwen2.5:7b` | Chat model; the 4-bit build is meant to fit in 8 GB of VRAM | Done |
| `GRAPHRAG_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model | Done |
| `GRAPHRAG_DB_PATH` | `./data/graph.db` | SQLite file for chunks, vectors and the graph; its folder is created if missing | Done |
| `GRAPHRAG_MODE` | `hybrid` | Default retrieval mode: `vector`, `graph` or `hybrid` | Planned |

## API

| Method | Endpoint | Description | Status |
|--------|----------|-------------|--------|
| `GET` | `/health` | Service status and version | Done |
| `POST` | `/documents` | Upload a UTF-8 `.md` or `.txt` file of up to 1 MB (multipart field `file`); chunk, embed and extract the graph. A file with an existing name replaces the old version. `502` if the LLM server fails, with nothing stored | Done |
| `GET` | `/documents` | List documents with their chunk, entity and relation counts | Done |
| `DELETE` | `/documents/{id}` | Delete a document and the graph data only it supported (`404` if unknown) | Done |
| `POST` | `/search` | Top-k chunks for a query in `vector`, `graph` or `hybrid` mode | Planned |
| `POST` | `/ask` | Grounded answer with inline `[n]` markers and citations | Planned |
| `GET` | `/entities/{name}` | An entity, its relations and their source chunks | Planned |

`/search` and `/ask` will follow the [citerag](https://github.com/Junaidjameel773/citerag) request and response shape, so ragbench can score this service without changes.

## Development

```bash
uv sync                      # install dependencies
uv run pytest                # run tests
uv run ruff check .          # lint
uv run ruff format .         # format
uv run ruff format --check . # verify formatting (CI)
```

Tests and CI run on CPU with a fake LLM. Extraction and benchmarks with real models run separately on a local GPU.

## Roadmap

Progress is tracked in [milestones](https://github.com/Junaidjameel773/graph-rag/milestones).

- **v0.1 Core graph:** LLM client, entity and relation extraction, first run on a real model, SQLite store, ingestion
- **v0.2 Retrieval and answers:** vector, graph and hybrid search, cited answers, entity lookup
- **v0.3 Compare and ship:** multi-hop question set, ragbench comparison, Docker, usage guide, release

## License

[MIT](LICENSE)
