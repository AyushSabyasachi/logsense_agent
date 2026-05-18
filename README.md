# LogSense Agent
### Intelligent API Log Analyzer & Debugging Agent

A local, privacy-first AI agent that ingests logs from **Django REST**, **Celery**, **Docker**, and **Redis**, embeds them into a vector store, and answers natural-language debugging queries using a ReAct tool-calling loop — all running on your machine via **Ollama** and **ChromaDB**.

---

## Architecture

```
Log Files  ──►  Ingestion (parse + chunk)
                     │
                     ▼
           Ollama Embeddings (nomic-embed-text)
                     │
                     ▼
            ChromaDB (local persistent)
                     │
            ◄────────┘  retrieve top-k
            │
     ReAct Agent Loop  (Ollama LLM: llama3.2)
      ├── search_logs        ← semantic search
      ├── filter_by_level    ← ERROR / WARNING / INFO
      ├── count_errors       ← stats per source
      ├── get_recent_logs    ← latest entries
      └── get_chunk_by_id   ← full traceback fetch
            │
            ▼
     Rich CLI (grounded, cited response)
```

---

## Prerequisites

1. **Ollama** installed and running
   ```bash
   ollama serve
   ```

2. Pull the required models
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
   > Swap `llama3.2` for `mistral` or `qwen2.5` if preferred — update `config.py` or pass `--model`.

3. Python 3.10+

---

## Setup

```bash
cd logsense_agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### 1 — Ingest logs
```bash
python main.py ingest --logs sample_logs/
```
Parses all `.log` files, groups multi-line tracebacks, embeds with `nomic-embed-text`, and stores in ChromaDB.

### 2 — Start the chat
```bash
python main.py chat
```

### Ingest and chat in one step
```bash
python main.py ingest --logs sample_logs/ --chat
```

### Use a different model
```bash
python main.py chat --model mistral
```

### Check vector store status
```bash
python main.py status
```

---

## Example Queries

| Query | What the agent does |
|---|---|
| `Why did the model upload fail at 10:26?` | Searches Django + Celery logs, traces ValidationError → MaxRetries chain |
| `What caused the Redis issues?` | Finds slow commands, memory pressure, and connection timeouts in Redis logs |
| `Show all errors across all sources` | Calls `filter_by_level(ERROR, all)` + summarises |
| `Give me a timeline between 10:26 and 10:30` | Cross-source correlation of Django 500s, Celery retries, Docker restarts |
| `Was the DB connection failure related to Redis?` | Multi-tool reasoning across docker + redis + django logs |

---

## Project Structure

```
logsense_agent/
├── main.py                  ← Typer CLI entry point
├── config.py                ← LLM model, embed model, ChromaDB path
├── requirements.txt
│
├── ingestion/
│   └── parser.py            ← Log parsing, traceback grouping, auto source detection
│
├── retrieval/
│   └── store.py             ← ChromaDB wrapper + Ollama embedding calls
│
├── agent/
│   ├── tools.py             ← Tool definitions (JSON schema) + dispatcher
│   └── react_agent.py       ← ReAct loop using Ollama native tool calling
│
├── cli/
│   └── interface.py         ← Rich terminal UI: banner, progress, chat loop
│
└── sample_logs/
    ├── django.log            ← Sample Django REST API logs
    ├── celery.log            ← Sample Celery worker logs
    ├── docker.log            ← Sample Docker container logs
    └── redis.log             ← Sample Redis server logs
```

---

## Configuration (`config.py`)

| Key | Default | Description |
|---|---|---|
| `LLM_MODEL` | `llama3.2` | Ollama LLM for reasoning |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CHROMA_PATH` | `./chroma_db` | Local ChromaDB persistence path |
| `TOP_K` | `6` | Default number of search results |
| `MAX_ITER` | `8` | Max ReAct iterations per query |

---

## Adding Your Own Logs

Point `--logs` to any directory containing `.log` files. Sources are auto-detected from filenames:

| Filename contains | Detected source |
|---|---|
| `django`, `api`, `wsgi` | `django` |
| `celery`, `worker`, `beat` | `celery` |
| `docker`, `container` | `docker` |
| `redis` | `redis` |

Multi-line tracebacks are automatically grouped with their triggering error line.
