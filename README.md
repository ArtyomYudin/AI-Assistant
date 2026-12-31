# AI-Assistant · RAG for IT Support

**English** · [Русский](README.ru.md)

Enterprise-grade RAG system for the IT support knowledge base: CCTV cameras, servers, VLANs, access control, telephony, regulations, and runbooks. Runs on AMD Instinct MI50 (gfx906 / ROCm) and supports **triple hybrid retrieval** (dense + BM25 + MaxSim), optional cross-encoder re-ranking, tool-calling, and SSE streaming.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![Milvus](https://img.shields.io/badge/Milvus-2.6.24-orange.svg)](https://milvus.io/)
[![ROCm](https://img.shields.io/badge/ROCm-6.3-red.svg)](https://rocm.docs.amd.com/)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-hipBLAS-blueviolet.svg)](https://github.com/ggerganov/llama.cpp)
![Tests](https://github.com)

---

## ✨ Features

- **FRIDA-Embeddings-V2-2B** — multimodal embeddings: dense (2048, Matryoshka 2048/1024/512) + per-token multivectors (128-dim). Supports both text and images natively.
- **Triple hybrid retrieval** — dense (HNSW, COSINE) + BM25 (`SPARSE_INVERTED_INDEX`, native Milvus `FunctionType.BM25`) + **MaxSim / ColBERT-style late interaction** over `token_vectors[emb]`. Optional external reranker (`bge-reranker-v2-m3`) as the final stage; `RRFRanker(k=60)` when no external reranker is configured.
- **Token-aware chunking** — chunk size measured in **FRIDA tokens** via the model's own tokenizer, not in characters. Fallback to `tiktoken` with Russian calibration when the tokenizer is not available.
- **Whole-doc preservation** — documents up to `WHOLE_DOC_MAX_TOKENS=1500` are kept as a single chunk (cameras list, port registry, VLANs). Larger documents are split by Markdown headers, then recursively by tokens (`separators` puts `"\n```"` first to protect code blocks).
- **DOCX → Markdown via Docling** — extracts text, tables, and **screenshots**. Images are saved to storage and reinserted into Markdown as `![Image](url)`. LLM is instructed to keep them **inline** in its response at the same positions.
- **Image storage abstraction** — `ImageStorage` interface: `LocalImageStorage` (files under `static/images/`, served by FastAPI) + `S3ImageStorage` stub. Backend switch via `IMAGE_STORAGE_BACKEND=local|s3`.
- **LLM via llama.cpp** — OpenAI-compatible `/v1` endpoint from `llama-server` (hipBLAS on ROCm). Model: **T-lite-it-2.1-GGUF**.
- **Universal tool-check** — routing by *domain match* against tool descriptions. Supports multiple `tool_calls` in a single turn, mixed questions (tool + RAG), and clarification questions when the domain is ambiguous.
- **Tool-calling** — `check_mail_logs`, `check_gateway_status`, `get_exchange_mailbox_info`, `get_wifi_overview`. Each tool's description declares `ОБЛАСТЬ` (domain) and `КОГДА ВЫЗЫВАТЬ` (triggers); no domain enumeration in the system prompt.
- **Multi-collection routing** — query embedding → cosine to collection centroids → `pick_collections(top_k=2, min_margin=0.1)`.
- **Per-collection threshold** — relative threshold `max_score × 0.3` inside each collection, so secondary sources don't lose to the leader on compound questions.
- **Broad-intent handling** — queries like "all cameras", "full list", "enumerate" get a lowered noise floor (`BROAD_INTENT_MIN_SIGNAL=0.005`) and pull the entire source document via `chunk_index` ordering.
- **Follow-up detection** — short pronoun-type queries stay on the previously used collection.
- **Context assembly in tool-flow** — RAG context is appended **after** `ToolMessage` with an explicit instruction to answer *all* parts of the question; router LLM's `content` is discarded (only `tool_calls` are kept).
- **Token-aware context** — history truncation, message summary, deterministic score ordering, `source`-aware fallback. `MAX_CONTEXT_TOKENS=11400`, `RESERVED_FOR_COMPLETION=2048`.
- **Three modes** — `rag` (strict context-only), `hybrid` (`[Контекст] > ToolMessage > memory`), `llm_only` (general knowledge, no internal data).
- **Streaming via SSE** — `/ask/sse` yields tokens as they are generated; `/ask/stream` for NDJSON.
- **Redis cache** — chat history (TTL 1–7 days) + query embeddings (TTL 24 h) + router state.
- **Two-tier LLM rate limiter** — concurrent stream limit with queue + sliding-window per-user.
- **AMD ROCm / gfx906** — tested on MI50 / MI60 (16–32 GB).

---

## 🏗️ Architecture

```
┌──────────┐   ┌──────────────────────┐   ┌──────────────┐
│ Frontend │──▶│ FastAPI /ask/sse     │──▶│   RAGCore    │
└──────────┘   └──────────────────────┘   └──────────────┘
                                                │
                    ┌───────────────────────────┼────────────────────────────┐
                    ▼                           ▼                            ▼
           ┌──────────────────┐        ┌──────────────────┐        ┌──────────────────┐
           │CollectionManager │        │  MilvusManager   │        │ LocalEmbeddings  │
           │  routing +       │        │  triple hybrid   │        │  FRIDA-V2 via    │
           │  expansion +     │        │  search +        │        │  HTTP :8000      │
           │  fallback        │        │  optional        │        │  (dense + tokens)│
           └──────────────────┘        │  reranker        │        └──────────────────┘
                    │                  └──────────────────┘                │
                    ▼                           │                           ▼
           ┌──────────────────┐                 ▼               ┌──────────────────┐
           │      Redis       │        ┌──────────────────┐     │ FRIDA-V2-2B      │
           │  router state    │        │ Milvus 2.6.24    │     │ (multimodal,     │
           │  history         │        │ HNSW + BM25 +    │     │  T5-based)       │
           │  embedding cache │        │ MAX_SIM_COSINE   │     └──────────────────┘
           └──────────────────┘        └──────────────────┘
                                                │
                                                ▼
                                      ┌──────────────────┐
                                      │ bge-reranker-v2- │
                                      │ m3 @ :8002       │
                                      │ (optional)       │
                                      └──────────────────┘

                                      ┌──────────────────┐
                                      │ llama.cpp        │
                                      │ llama-server     │
                                      │ T-lite-it-2.1-   │
                                      │ GGUF @ :8001     │
                                      │ + tool-calling   │
                                      └──────────────────┘
```

### Request pipeline

1. **Polite check** — "hi", "thanks" → instant reply without LLM.
2. **Parallel**: `retriever` + history from Redis. In `llm_only` mode, only history is loaded. Both the initial search and the follow-up retry are skipped.
3. **Tool-check** — router LLM decides if a tool is needed. Outcomes:
   - **A.** `tool_calls` → `_tool_flow`: tools execute, RAG context is appended **after** `ToolMessage`.
   - **B.** `content` ending with `?` and `< 300 chars` → clarification shown to user, retrieval cancelled, no RAG.
   - **C.** Empty or non-clarification `content` → `_rag_flow` (no "draft" from router).
4. **Router**: query dense embedding → cosine to collection centroids → `pick_collections(top_k=2, min_margin=0.1)`.
5. **Parallel triple hybrid search** in selected collections: dense + BM25 + MaxSim (when `query_tokens` available). Optional external reranker.
6. **Per-collection threshold**: `max(local_max × 0.3, 0.03)` inside each collection.
7. **Merge + dedup by hash + per-source cap = 2**.
8. **Small-to-big expansion** — for broad intent or high-scoring top chunk, pull all chunks of that source from the collection (`chunk_index` order).
9. **Fallback**: if `docs < max(2, N_collections)` — scan remaining collections.
10. **Context assembly** — build `[Контекст]` from documents, inline images preserved (`![Image](url)`).
11. **LLM streaming** through `ChatOpenAI.astream(messages)` → llama.cpp `/v1/chat/completions`.
12. **Attachments** — if LLM dropped image URLs from its answer, `attachments` event is yielded as fallback (with filter `url in full`).
13. **Save history** to Redis.

---

## 🧰 Tech stack

| Component | Technology | Role |
|---|---|---|
| **LLM** | [T-lite-it-2.1-GGUF](https://huggingface.co/t-tech/T-lite-it-2.1) via `llama-server` (llama.cpp + hipBLAS) | Answer generation + tool-calling |
| **Embeddings** | [FRIDA-Embeddings-V2-2B](https://huggingface.co/ai-forever) | Dense (2048, Matryoshka) + per-token multivectors (128) + multimodal (text + images) |
| **Reranker** | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) via `sentence-transformers` (optional) | Cross-encoder re-ranking; disabled when `RERANKER_BASE_URL` empty |
| **Vector DB** | Milvus 2.6.24 | HNSW (dense) + BM25 (sparse) + `ARRAY<STRUCT>` (MaxSim) |
| **Cache / History** | Redis 7 | Router state, chat history, embedding cache |
| **API** | FastAPI + `sse-starlette` | `/ask/sse`, `/ask/stream`, `/health`, `/index` |
| **UI** | Gradio | Chat interface with inline image rendering |
| **DOCX parsing** | [Docling](https://github.com/DS4SD/docling) | Text + tables + image extraction, saved as separate PNG |
| **PDF parsing** | `PyPDF2` (text-only) | Legacy path; see *Known limitations* |
| **Image storage** | Local filesystem (`static/images/`) | Served by FastAPI; abstracted for future S3 |
| **GPU** | AMD Instinct MI50 (gfx906) | 2× cards: LLM on GPU0, embed/rerank on GPU1 |
| **Orchestration** | Docker Compose | 8 containers |
| **CI/CD** | GitHub Actions → Harbor | Tag-based image builds |

---

## 🚀 Quick start

### Requirements

- Docker 24+ and Docker Compose v2
- AMD GPU with ROCm 6.3+ (for GPU-accelerated LLM / embeddings / reranker)
- ≥ 64 GB RAM, ≥ 60 GB disk for models
- Milvus dependencies: `etcd`, `minio`

### 1. Clone

```bash
git clone https://github.com/<your-org>/ai-assistant.git
cd ai-assistant
```

### 2. Download models

```bash
mkdir -p /storage/models
# LLM (~5 GB in Q4_K_M GGUF)
huggingface-cli download t-tech/T-lite-it-2.1-GGUF \
  --local-dir /storage/models/t-tech/T-lite-it-2.1-GGUF
# Embeddings (FRIDA V2 — multimodal, ~5 GB)
huggingface-cli download ai-forever/FRIDA-Embeddings-V2-2B \
  --local-dir /storage/models/ai-forever/FRIDA-Embeddings-V2-2B
# Reranker (optional)
huggingface-cli download BAAI/bge-reranker-v2-m3 \
  --local-dir /storage/models/bge-reranker-v2-m3
```

### 3. Configure `.env`

```env
# Redis
REDIS_HOST=YOUR_HOST_IP
REDIS_PORT=6379

# Milvus
MILVUS_URI=http://YOUR_HOST_IP:19530

# LLM (llama.cpp)
LLM_NAME=T-lite-it-2.1
LLM_MODEL_PATH=/models/t-tech/T-lite-it-2.1-GGUF
LLM_MODEL_TOKENIZER_PATH=/models/t-tech/T-lite-it-2.1-tokenizer
LLM_BASE_URL=http://YOUR_HOST_IP:8001/v1

# Embeddings (FRIDA V2)
EMBEDDING_NAME=ai-forever/FRIDA-Embeddings-V2-2B
EMBEDDING_BASE_URL=http://YOUR_HOST_IP:8000/v1
EMBEDDING_MODEL_PATH=/models/ai-forever/FRIDA-Embeddings-V2-2B

# Reranker (optional — leave empty to use native RRFRanker)
RERANKER_BASE_URL=http://YOUR_HOST_IP:8002

# Image storage (local by default)
IMAGE_STORAGE_BACKEND=local
STATIC_IMAGES_DIR=static/images
STATIC_IMAGES_URL_PREFIX=/static/images
# STATIC_IMAGES_BASE_URL=http://YOUR_HOST_IP:8008   # for Gradio on another port

# Mode: rag | hybrid | llm_only
MODE=hybrid

# JWT
JWT_SECRET=change_me
JWT_ALGO=HS256
```

> Embeddings/LLM/reranker URLs are read from `RAGConfig` (some from env, some hardcoded in `rag_config.py` — see *Known limitations*).

### 4. Launch

```bash
docker compose -f docker-compose-frida.yaml up -d
docker compose -f docker-compose-frida.yaml logs -f rag-api
```

Services:

| Service | URL |
|---|---|
| RAG API | http://localhost:8008/docs |
| Gradio UI | http://localhost:7860 |
| Embeddings (FRIDA V2) | http://localhost:8000 |
| Reranker | http://localhost:8002 |
| LLM (llama.cpp) | http://localhost:8001 |
| Milvus | http://localhost:19530 |

### 5. Index documents

```bash
# Index every subfolder of DATA_DIR as a separate collection
curl -X POST http://localhost:8008/index \
  -H "Authorization: Bearer <jwt>"
```

Documents live in `scraped_data/<collection_name>/`:

```
scraped_data/
├── cameras/
│   └── cameras.md
├── acti_nvr/
│   └── nvr-servers.md
└── it_runbooks_and_reglaments/
    ├── vlan-registry.md
    ├── outlook-setup.docx      ← DOCX + screenshots supported
    └── policy.md
```

**Supported formats**: `.md`, `.txt`, `.pdf` (text-only), `.docx` (Docling: text + tables + embedded images).

### 6. Smoke test

```bash
curl -N "http://localhost:8008/ask/sse?question=which+cameras+are+on+the+2nd+floor" \
  -H "Authorization: Bearer <jwt>"
```

---

## 📡 API

### `GET /health`

```json
{
  "status": "ok",
  "checks": {
    "milvus": "ok",
    "redis": "ok",
    "embeddings": "ok",
    "llm": "ok"
  },
  "llm_limiter": {
    "max_concurrent": 2,
    "active": 0,
    "available_slots": 2,
    "max_queue_wait_s": 30,
    "max_per_user_per_min": 10
  }
}
```

### `POST /index`

Indexes every subfolder of `DATA_DIR` as a separate Milvus collection.

```json
{"status": "indexed", "triggered_by": "user-sub"}
```

### `GET /ask/sse`

SSE streaming. Requires JWT. `session_id = user_id` (history is bound to the user).

Event types:

| `type` | Payload | When |
|---|---|---|
| `status` | `text` | "🔍 Ищу информацию...", "🛠️ Выполняю внешний запрос..." |
| `response` | `text` | Streaming chunk of the answer |
| `attachments` | `items: [{url, title, source}]` | Fallback for images LLM dropped from its answer |
| `info` | `text` | "Информация не найдена" (rag mode) |
| `error` | `text` | Generation error |

### `POST /ask/stream`

NDJSON streaming for clients without SSE.

### `POST /merge-session`

Moves chat history from an anonymous session into an authenticated one after login.

---

## ⚙️ Key configuration

All parameters live in `config/rag_config.py` and are overridable via `.env` (where marked).

### Retrieval / routing

| Parameter | Default | Description |
|---|---|---|
| `ROUTER_MIN_MARGIN` | `0.1` | Min gap between top-1 and top-2 collection to include the second |
| `COLLECTION_THRESHOLD_RATIO` | `0.3` | Relative threshold inside a collection: `max_score × ratio` |
| `COLLECTION_MIN_ABSOLUTE` | `0.03` | Absolute floor to drop noisy collections |
| `BROAD_INTENT_MIN_SIGNAL` | `0.005` | Noise floor for broad-intent queries (composite cross-encoder scores are lower) |
| `PER_SOURCE_CAP` | `2` | Max chunks per file in the final context |
| `K` | `6` | Documents to keep after reranker |
| `FETCH_K` | `20` | Candidates Milvus returns before reranker |
| `EXPANSION_MODE` | `smart` | `off` / `always` / `smart` (broad-intent aware) |
| `EXPANSION_THRESHOLD` | `0.6` | Top-score threshold to expand a source |
| `MAX_EXPANDED_SOURCES` | `2` | Cap on sources to expand |
| `MAX_CHUNKS_PER_SOURCE` | `15` | Safety cap when pulling a source |
| `EXPANSION_SKIP_MAX_MATCHED` | `1` | Skip expansion if matched chunks ≤ N |
| `EXPANSION_SKIP_SCORE` | `0.9` | and top-score ≥ this (narrow, confident query) |

### Chunking (token-based, FRIDA-V2)

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_MAX_CHUNK_TOKENS` | `500` | Chunk size **in FRIDA tokens** |
| `EMBEDDING_CHUNK_OVERLAP_TOKENS` | `80` | Overlap in tokens |
| `WHOLE_DOC_MAX_TOKENS` | `1500` | Documents below this are kept as one chunk |
| `BM25_BODY_LIMIT` | `1500` | BM25 body length cap (tokens) — must cover `WHOLE_DOC` |
| `EMBEDDING_MODEL_PATH` | `/models/.../FRIDA-Embeddings-V2-2B` | Path for tokenizer (fallback to `tiktoken` + ×0.75 for Russian) |

### Embedding / Milvus

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_DENSE_DIM` | `2048` | Matryoshka truncation: 2048 / 1024 / 512 |
| `EMBEDDING_TOKEN_DIM` | `128` | Per-token multivector dimension |
| `EMBEDDING_MAX_TOKENS_PER_CHUNK` | `256` | Max capacity of `token_vectors` in schema |
| `RECREATE_COLLECTION` | `True` | Drop + recreate on index (set `False` on prod) |
| `DROP_ALL_COLLECTIONS` | `True` | Full wipe on startup (set `False` on prod) |

### LLM / context

| Parameter | Default | Description |
|---|---|---|
| `LLM_MAX_TOKEN` | `2048` | Max tokens generated by LLM |
| `LLM_TEMPERATURE` | `0.2` | Low temp for factual answers |
| `LLM_MAX_CONCURRENT` | `2` | Max concurrent LLM streams |
| `LLM_MAX_QUEUE_WAIT` | `30` | Max seconds a request waits for a free slot |
| `LLM_MAX_PER_USER_PER_MIN` | `10` | Per-user sliding window (0 disables) |
| `MAX_CONTEXT_TOKENS` | `11400` | Total LLM context budget |
| `MAX_HISTORY_TOKENS` | `4000` | History budget for the RAG branch |
| `MAX_TOOL_HISTORY_TOKENS` | `3500` | History budget for tool-check |
| `RESERVED_FOR_COMPLETION` | `2048` | Reserve for LLM completion (≥ `LLM_MAX_TOKEN`) |
| `MAX_QUESTION_TOKENS` | `2000` | Question token cap |

### Image storage

| Parameter | Default | Description |
|---|---|---|
| `IMAGE_STORAGE_BACKEND` | `local` | `local` / `s3` (S3 stub — NotImplementedError) |
| `STATIC_IMAGES_DIR` | `static/images` | Local directory for extracted images |
| `STATIC_IMAGES_URL_PREFIX` | `/static/images` | URL prefix served by FastAPI |
| `STATIC_IMAGES_BASE_URL` | `""` | Prefix for Gradio when it's on a different port |

### Tuning recipes

- **More context, less noise**: `PER_SOURCE_CAP=1`, `COLLECTION_THRESHOLD_RATIO=0.4`
- **Compound questions** (cameras + servers): `ROUTER_MIN_MARGIN=0.15`, `PER_SOURCE_CAP=3`
- **Speed**: `FETCH_K=10`, `K=5`, `EXPANSION_MODE=off`
- **Broad "list everything"**: `EXPANSION_MODE=always`
- **Disable reranker**: `RERANKER_BASE_URL=` (empty) → falls back to `RRFRanker(k=60)`

---

## 📝 Document format

### Markdown

Every `.md` document should start with:

```markdown
# Document title
<!-- bm25: keywords synonyms object subnet vlan cameras server -->

Short 2–3 line summary: key facts, IPs, links to related docs.

## Section 1
...body up to ~500 tokens...

## Section 2
...
```

| Element | How to write | Why |
|---|---|---|
| `# H1` | One per document | Becomes `title` for every chunk |
| `<!-- bm25: ... -->` | 15–25 synonyms, key phrases, IPs | Enriches BM25; stripped from body |
| Intro paragraph | 3–5 key facts | Answers overview questions |
| `## H2` | One logical unit (floor, service, VLAN) | Becomes one chunk |
| Body | Prefer `- **key** — value` | Avoids recursive splitting |

### DOCX with images

`.docx` files are converted via **Docling**: text + tables → Markdown, embedded images → saved as separate PNGs and reinserted into Markdown as `![Image](url)`.

Images are stored under `static/images/<collection>/<doc>/<hash>_<name>.png` and served at `/static/images/...`.

LLM is instructed to **preserve `![Image](url)`** in its response at the same relative position. If the model drops them, `attachments` event provides fallback URLs.

---

## 📂 Project structure

```
.
├── api/
│   └── app.py                        # FastAPI: /ask/sse, /index, /health, mount /static
├── config/
│   └── rag_config.py                 # All parameters via env
├── core/
│   ├── rag_core.py                   # RAGCore — thin facade
│   │
│   ├── orchestration/
│   │   ├── answer_generator.py       # Streaming: tool-flow + RAG-flow, attachments
│   │   ├── collection_manager.py     # Multi-collection routing + expansion + fallback
│   │   ├── prompt_builder.py         # Context assembly + token-aware truncation
│   │   └── prompt_diagnostics.py     # Prompt token distribution + debug dumps
│   │
│   ├── models/
│   │   ├── model_provider.py         # Lazy LLM / embeddings / tool_check_llm
│   │   ├── local_embeddings.py       # FRIDA V2 via httpx (dense + tokens + multimodal)
│   │   └── rate_limiter.py           # Two-tier LLM limiter
│   │
│   ├── storage/
│   │   ├── milvus_manager.py         # Triple hybrid search + optional reranker
│   │   ├── image_storage.py          # ImageStorage ABC + Local + S3 stub
│   │   ├── chat_history.py           # RedisChatHistory
│   │   └── embedding_cache.py        # RedisEmbeddingCache
│   │
│   ├── ingestion/
│   │   ├── document_loader.py        # MD/TXT/DOCX loader (Docling), images
│   │   ├── document_converter.py     # Docling wrapper
│   │   ├── splitter.py               # Token-aware Markdown splitter (FRIDA tokens)
│   │   └── document_indexer.py       # load + split + embed + insert into Milvus
│   │
│   ├── tools/
│   │   ├── registry.py               # ALL_TOOLS / TOOL_REGISTRY
│   │   ├── executor.py               # Tool execution + tool-flow validation
│   │   ├── mail_audit_tool/          # check_mail_logs (SSH + journalctl)
│   │   ├── gateway_tool/             # check_gateway_status (postfix/rspamd/redis)
│   │   ├── exchange_tool/            # get_exchange_mailbox_info (Exchange + AD)
│   │   └── wifi_tool/                # get_wifi_overview (Cisco WLC)
│   │
│   └── common/
│       ├── settings.py               # get_config() — cached RAGConfig
│       ├── text.py                   # count_tokens, count_embed_tokens, hash_text, BM25/markdown
│       ├── auth.py                   # JWT / get_current_user
│       ├── polite_detector.py        # Regex "thanks / hi" detector
│       └── eval.py                   # Streaming keyword coverage eval
│
├── ui/
│   └── app.py                        # Gradio UI (inline images + attachments fallback)
├── docker/
│   ├── Dockerfile                    # RAG API
│   ├── Dockerfile.rag-gradio         # Gradio UI
│   ├── Dockerfile.frida-embed        # FRIDA V2 server
│   ├── Dockerfile.reranker           # bge-reranker server
│   └── Dockerfile.llama-cpp          # llama-server (hipBLAS) for T-lite-it-2.1-GGUF
├── static/
│   └── images/                       # Extracted screenshots from DOCX/PDF
├── scraped_data/                     # Documents per collection
├── docker-compose-frida.yaml
└── .env.example
```

### Layer dependencies

```
rag_core.py  →  orchestration  →  { models, storage, ingestion, tools, common }
                                          ↓
                                       common
```

- `orchestration/` makes decisions (prompt, source, tool).
- `models/` is the only layer that opens HTTP to LLM / FRIDA.
- `storage/` is the only layer that talks to Milvus, Redis, image storage.
- `ingestion/` runs offline via `/index`.
- `tools/` is a self-contained plugin surface.
- `common/` is stateless helpers.

---

## 🔧 Deployment

### Dockerfile for llama.cpp (hipBLAS)

```dockerfile
FROM rocm/dev-ubuntu-22.04:6.3-complete

RUN apt-get update && apt-get install -y \
    git cmake build-essential wget libuv1-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone https://github.com/ggerganov/llama.cpp.git
WORKDIR /app/llama.cpp

RUN mkdir build && cd build && \
    cmake .. \
      -DLLAMA_HIPBLAS=ON \
      -DLLAMA_CUDA=OFF \
      -DLLAMA_ACCELERATE=OFF \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_SERVER=ON \
      -DCMAKE_BUILD_TYPE=Release && \
    make -j$(nproc)

EXPOSE 8001

CMD ["./build/bin/llama-server", \
     "-m", "/models/model.gguf", \
     "--host", "0.0.0.0", "--port", "8001", \
     "--ctx-size", "4096", "--n-gpu-layers", "40"]
```

### CI/CD

GitHub Actions builds and pushes images to Harbor on `v*` tags:

- `ai-assistant/rag` — main API + UI
- `ai-assistant/reranker` — reranker service
- `ai-assistant/llama-cpp` — llama-server image

```bash
git tag v1.2.0 && git push origin v1.2.0
```

### Full re-index

```bash
# Wipes all collections and Redis router state
DROP_ALL_COLLECTIONS=true docker compose -f docker-compose-frida.yaml up -d --force-recreate rag-api
# After it's done, set the flag back to false in .env
```

---

## ⚠️ Known limitations

1. **PDF is text-only** — `PyPDF2` produces flat text without tables. For PDF with tables/images, convert to `.docx` or `.md` first; or extend `document_loader.py` to use Docling for PDF too (it's already configured in `document_converter.py`).
2. **Tokenizer fallback** — if `EMBEDDING_MODEL_PATH` / `LLM_MODEL_TOKENIZER_PATH` don't point to a directory with `tokenizer.json`, `tiktoken` is used with ×0.75 calibration for Russian. Token counts will be approximate (~10% off). Fix: ensure `tokenizer.json` exists in the model folder.
3. **`*_BASE_URL` are partially hardcoded** — some URLs live in `config/rag_config.py` and are not read from env. Override via env (where marked) or subclass.
4. **S3 image storage is a stub** — `S3ImageStorage` raises `NotImplementedError`. When the system needs multi-instance deployment, implement it (~20 lines with boto3).
5. **Reranker is optional but recommended** — without external reranker, Milvus uses `RRFRanker(k=60)` which merges dense + BM25 + MaxSim scores. For most queries this is enough; cross-encoder improves quality on ambiguous queries.
6. **Tool registry is intentionally minimal** — 4 tools active (`check_mail_logs`, `check_gateway_status`, `get_exchange_mailbox_info`, `get_wifi_overview`). Adding a new tool requires only its description in `registry.py` — universal tool-check prompt picks it up automatically.
7. **Router LLM content is stripped** — if tool-check produces non-empty `content` with `tool_calls`, it's discarded (only `tool_calls` kept). Prevents "draft" content from polluting the RAG prompt.
8. **Clarification flow** — tool-check may return a `content` ending with `?` (short) for ambiguous domains/subjects. Currently shown to user; follow-up Q&A continues via history. Not implemented: automatic re-run after user replies (would need explicit "continue" state).

---

## 🧪 Testing

```bash
# E2E via SSE
curl -N "http://localhost:8008/ask/sse?question=show+all+cameras+on+the+first+floor" \
  -H "Authorization: Bearer <jwt>"

# Health
curl http://localhost:8008/health

# Check chunk token distribution (during indexing)
# In logs, look for:
#   "Коллекция cameras: chunks=1, avg_tokens=433.0, min_tokens=433, max_tokens=433"
#   "split_by_headers: 1 документов → 1 чанков (avg_tokens=433.0, max_tokens=433)"
```

---

## 📊 Performance

Measured on MI50 (32 GB):

| Stage | Time |
|---|---|
| Router | ~5–10 ms |
| Hybrid search (dense + BM25 + MaxSim, 1 collection) | ~150–300 ms |
| Reranker (30 pairs, fp16) | ~140 ms |
| Context build | ~5 ms |
| First LLM token | ~500–700 ms |
| Full RAG answer (~150 tokens) | ~2.5 s |
| Full compound answer (2 collections, tool + RAG) | ~3.5–5 s |

---

## 🤝 Contributing

Contributions are welcome. Please open an issue or a pull request on GitHub. For significant changes, discuss the design first.

1. Fork the repo
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

---

## 📄 License

*This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.*

---

## 🙏 Acknowledgements

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — LLM inference (hipBLAS on ROCm)
- [Milvus](https://milvus.io/) — vector database (HNSW + BM25 + MaxSim)
- [sentence-transformers](https://www.sbert.net/) — reranker
- [Docling](https://github.com/DS4SD/docling) — DOCX/PDF parsing + image extraction
- [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) — `bge-reranker-v2-m3`
- [t-tech](https://huggingface.co/t-tech) — LLM T-lite-it-2.1
  - [SberDevices](https://huggingface.co/ai-forever) — FRIDA-Embeddings-V2-2B