# M2A Text-Only Add/Search Service

This repository is a benchmark-serving adaptation of the official **M2A: Multimodal Memory Agent with Dual-Layer Hybrid Memory for Long-Term Personalized Interactions** codebase.

It keeps the original M2A memory stack, then adds a lightweight HTTP service for benchmark systems that call `/add` and `/search`. The deployed evaluation mode is text-only and can run without the multimodal image embedding pipeline.

## Version Disclosure

- Upstream project: `Little-Fridge/M2A`
- Upstream base commit: `edd8c3b75bae8b2c9c1a0ac8ed67e38c2c2723f8`
- Upstream commit date: `2026-02-20T20:00:24+08:00`
- Upstream project version: `0.1.0` from `pyproject.toml`
- This repository: local adaptation for text-only memory benchmark serving
- HTTP memory API version string: `M2AMemoryAPI/1.0`
- Text embedding API version string: `M2ATextEmbedding/1.0`

## What Changed From Official M2A

The changes are intentionally small and focused on benchmark serving.

### 1. Text-only mode

Official M2A initializes both text and multimodal embedding components. This adaptation adds `memory.text_only` so text-only benchmarks can skip image embedding setup.

Changed files:

- `agent/config.py`
  - Adds `MemoryConfig.text_only`.
- `agent/m2a.py`
  - Passes `text_only` into `SemanticStore`.
- `eval_wrapper.py`
  - Preserves `text_only` when the evaluation wrapper recreates stores.
- `agent/stores/semantic.py`
  - Accepts `text_only` in `SemanticStore`.
  - Does not initialize `MultimodalEmbedder` when `text_only = true`.
  - Does not create or query `image_embs` in text-only mode.
  - Raises a clear error if image embedding helpers are called while multimodal embedding is disabled.

### 2. Milvus Lite reload fix

`agent/stores/semantic.py` adds `_load_collection_if_exists()` and loads existing collections during startup. This avoids failures after restarting a process when Milvus Lite collections exist on disk but are not loaded before search/query operations.

### 3. Benchmark `/add` and `/search` HTTP API

`memory_api_server.py` is new. It exposes:

- `GET /health`
- `POST /add`
- `POST /search`
- aliases `POST /v1/add` and `POST /v1/search`

It supports two backends:

- `hash`: dependency-light retrieval baseline, useful for smoke tests.
- `m2a-text`: uses M2A raw and semantic stores in text-only mode.

For `m2a-text`, each `user_id` gets isolated raw and semantic databases under `memory_api_m2a_data/<user_id>/`. This matches benchmark workloads where different users/conversations must not share memories.

### 4. Direct, agent, and both update modes

`memory_api_server.py` adds `--m2a-update-mode`:

- `direct`: directly indexes submitted messages into M2A text stores without calling an LLM. This is the fastest and most reproducible benchmark-serving mode.
- `agent`: sends messages through M2A's original LLM memory-update agent.
- `both`: runs the agent path and also directly indexes submitted chunks.

The server deployment used for leaderboard testing used `direct` mode.

### 5. Read/write locking for concurrent requests

`memory_api_server.py` adds a per-user `ReadWriteLock`:

- `/search` uses a read lock, so multiple searches for the same `user_id` can run concurrently.
- `/add` uses a write lock, so writes remain exclusive for that same `user_id`.
- The lock gives priority to waiting writers to avoid starving `/add` during heavy search traffic.

This replaces a single coarse lock that serialized all same-user requests.

### 6. HTTP server backlog tuning

`memory_api_server.py` adds `BenchmarkHTTPServer` with:

- `daemon_threads = True`
- `request_queue_size = 256`

This helps leaderboard-style clients that submit many concurrent requests at once.

### 7. Local OpenAI-compatible text embedding server

`text_embedding_server.py` is new. It serves a local sentence-transformer model through OpenAI-compatible endpoints:

- `GET /v1/models`
- `POST /v1/embeddings`

The tested configuration used `models/all-MiniLM-L6-v2` with 384-dimensional embeddings.

### 8. Remote service helpers

- `start_m2a_remote.sh` starts the local embedding server and the M2A memory API.
- `stop_m2a_remote.sh` stops processes recorded in pid files.

The helper scripts are convenience wrappers; production deployments should use systemd, supervisor, Docker, or another process manager.

## Repository Contents

- `agent/`: original M2A agent, memory manager, embeddings, and stores with text-only additions.
- `eval/`: original evaluation utilities.
- `data/`: dataset preprocessing helper from official M2A.
- `eval_wrapper.py`: evaluation wrapper, updated to respect text-only configuration.
- `memory_api_server.py`: benchmark `/add` and `/search` service.
- `text_embedding_server.py`: local OpenAI-compatible embedding service.
- `config.text_only.example.toml`: safe example config with placeholders.
- `start_m2a_remote.sh`, `stop_m2a_remote.sh`: service helper scripts.

Private runtime files are intentionally excluded: real `config*.toml`, API keys, logs, pid files, local model weights, Milvus/SQLite databases, and benchmark data.

## Installation

The upstream project uses `uv`:

```bash
uv venv
source .venv/bin/activate
uv sync
```

If you use plain `pip`, install the dependencies listed in `pyproject.toml` in a virtual environment.

## Configuration

Create a private config from the example:

```bash
cp config.text_only.example.toml config.text_only.toml
```

For direct mode, the LLM section is not used, but the text embedding section must point to a working embedding endpoint.

Do not commit your real `config.text_only.toml`; it may contain API keys.

## Start The Local Text Embedding Server

Download or place a sentence-transformer model at `models/all-MiniLM-L6-v2`, then run:

```bash
python text_embedding_server.py \
  --model models/all-MiniLM-L6-v2 \
  --device cuda \
  --batch-size 128 \
  --host 127.0.0.1 \
  --port 8010
```

Check it:

```bash
curl http://127.0.0.1:8010/v1/models
```

## Start The M2A Add/Search Service

Recommended text-only direct mode:

```bash
ulimit -n 65535
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

python memory_api_server.py \
  --backend m2a-text \
  --config config.text_only.toml \
  --m2a-update-mode direct \
  --host 0.0.0.0 \
  --port 8766
```

Health check:

```bash
curl http://127.0.0.1:8766/health
```

Example `/add`:

```bash
curl -X POST http://127.0.0.1:8766/add \
  -H 'Content-Type: application/json' \
  -d '{
    "request_id": "demo-1",
    "user_id": "user-a",
    "session_id": "session-a",
    "messages": [
      {"role": "user", "content": "Alice likes hiking and black coffee.", "timestamp": 1780000000000}
    ]
  }'
```

Example `/search`:

```bash
curl -X POST http://127.0.0.1:8766/search \
  -H 'Content-Type: application/json' \
  -d '{
    "user_id": "user-a",
    "query": "What drink does Alice like?",
    "top_k": 5
  }'
```

## Hash Baseline Mode

For smoke tests without M2A stores:

```bash
python memory_api_server.py --backend hash --host 127.0.0.1 --port 8765
```

To force the dependency-free hash retriever:

```bash
python memory_api_server.py --backend hash --embedding-backend hash
```

## Deployment Notes From The Tested Server

The leaderboard deployment used:

- `memory_api_server.py --backend m2a-text --m2a-update-mode direct --host 0.0.0.0 --port 8766`
- `text_embedding_server.py --model models/all-MiniLM-L6-v2 --device cuda --batch-size 128 --port 8010`
- `ulimit -n 65535`
- one per-user M2A store under `memory_api_m2a_data/<user_id>/`

Known operational caveat: per-user Milvus Lite stores can consume file descriptors and memory as the number of distinct users grows. For long-running public services, add context eviction/cleanup or move to a shared managed vector database.

## License

This adaptation keeps the upstream MIT license. See `LICENSE`.
