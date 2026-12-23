# AI-Assistant · RAG для ИТ-поддержки

[English](README.md) · **Русский**

Корпоративная RAG-система для поиска по базе знаний отдела ИТО: камеры видеонаблюдения, серверы, VLAN, СКУД, телефония, регламенты и инструкции. Работает на AMD MI50 (gfx906/ROCm), поддерживает **тройной гибридный поиск** (dense + BM25 + MaxSim), опциональный кросс-энкодерный реранкер, tool-calling и стриминг ответов через SSE.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com/)
[![Milvus](https://img.shields.io/badge/Milvus-2.6.24-orange.svg)](https://milvus.io/)
[![ROCm](https://img.shields.io/badge/ROCm-6.3-red.svg)](https://rocm.docs.amd.com/)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-hipBLAS-blueviolet.svg)](https://github.com/ggerganov/llama.cpp)

---

## ✨ Особенности

- **FRIDA-Embeddings-V2-2B** — мультимодальные эмбеддинги: dense (2048, Matryoshka 2048/1024/512) + per-token мультивекторы (128-dim). Поддерживают и текст, и изображения.
- **Тройной гибридный поиск** — dense (HNSW, COSINE) + BM25 (`SPARSE_INVERTED_INDEX`, нативный `FunctionType.BM25`) + **MaxSim / ColBERT-style late interaction** по `token_vectors[emb]`. Опциональный реранкер (`bge-reranker-v2-m3`) как финальная стадия; при отсутствии — `RRFRanker(k=60)`.
- **Чанкинг по токенам** — размер чанка в **токенах FRIDA** (через токенизатор модели), не в символах. Fallback на `tiktoken` с калибровкой под русский, если токенизатор недоступен.
- **Сохранение целых документов** — документы до `WHOLE_DOC_MAX_TOKENS=1500` токенов остаются одним чанком (списки камер, реестр портов, VLAN). Большие режутся по Markdown-заголовкам, затем рекурсивно по токенам (`separators` ставит `"\n```"` первым — защита блоков кода).
- **DOCX → Markdown через Docling** — извлекает текст, таблицы и **скриншоты**. Картинки сохраняются в storage и вставляются обратно в Markdown как `![Image](url)`. LLM инструктирована сохранять их **inline** в ответе на тех же позициях.
- **Абстракция хранилища изображений** — интерфейс `ImageStorage`: `LocalImageStorage` (файлы в `static/images/`, раздаются FastAPI) + заглушка `S3ImageStorage`. Переключение через `IMAGE_STORAGE_BACKEND=local|s3`.
- **LLM через llama.cpp** — OpenAI-совместимый `/v1` endpoint от `llama-server` (hipBLAS на ROCm). Модель: **T-lite-it-2.1-GGUF**.
- **Универсальный tool-check** — маршрутизация по *совпадению домена* с описаниями инструментов. Поддерживает несколько `tool_calls` в одном ответе, смешанные вопросы (tool + RAG) и уточняющие вопросы при неоднозначном домене.
- **Tool-calling** — `check_mail_logs`, `check_gateway_status`, `get_exchange_mailbox_info`, `get_wifi_overview`. В описании каждого инструмента — `ОБЛАСТЬ` (домен) и `КОГДА ВЫЗЫВАТЬ` (триггеры); перечисления доменов в системном промпте нет.
- **Multi-collection routing** — эмбеддинг запроса → косинус к центроидам коллекций → `pick_collections(top_k=2, min_margin=0.1)`.
- **Per-collection threshold** — относительный порог `max_score × 0.3` внутри коллекции, чтобы вторичные источники не проигрывали лидеру на составных вопросах.
- **Broad-intent** — запросы «все камеры», «полный список», «перечисли» получают пониженный noise floor (`BROAD_INTENT_MIN_SIGNAL=0.005`) и подтягивают весь документ-источник по `chunk_index`.
- **Follow-up detection** — короткие уточняющие вопросы остаются на предыдущей коллекции.
- **Сборка контекста в tool-flow** — RAG-контекст добавляется **после** `ToolMessage` с явной инструкцией ответить на *все* части вопроса; `content` роутера отбрасывается (остаются только `tool_calls`).
- **Token-aware контекст** — обрезка истории, резюме пропущенных сообщений, детерминированный порядок по score, `source`-aware fallback. `MAX_CONTEXT_TOKENS=11400`, `RESERVED_FOR_COMPLETION=2048`.
- **Три режима** — `rag` (строго по [Контексту]), `hybrid` (`[Контекст] > ToolMessage > память`), `llm_only` (общие знания, без внутренних данных).
- **Streaming через SSE** — `/ask/sse` отдаёт токены по мере генерации; `/ask/stream` для NDJSON.
- **Redis-кэш** — история диалогов (TTL 1–7 дней) + эмбеддинги запросов (TTL 24 ч) + состояние роутера.
- **Двухуровневый rate-limit LLM** — concurrent-лимит с очередью + sliding-window per-user.
- **AMD ROCm / gfx906** — протестировано на MI50/MI60 (16–32 ГБ).

---

## 🏗️ Архитектура

```
┌──────────┐   ┌──────────────────────┐   ┌──────────────┐
│ Frontend │──▶│ FastAPI /ask/sse     │──▶│   RAGCore    │
└──────────┘   └──────────────────────┘   └──────────────┘
                                                │
                    ┌───────────────────────────┼────────────────────────────┐
                    ▼                           ▼                            ▼
           ┌──────────────────┐        ┌──────────────────┐        ┌──────────────────┐
           │CollectionManager │        │  MilvusManager   │        │ LocalEmbeddings  │
           │  routing +       │        │  тройной         │        │  FRIDA-V2 via    │
           │  expansion +     │        │  гибрид +        │        │  HTTP :8000      │
           │  fallback        │        │  опц. reranker   │        │  (dense + tokens)│
           └──────────────────┘        └──────────────────┘        └──────────────────┘
                    │                           │                           │
                    ▼                           ▼                           ▼
           ┌──────────────────┐        ┌──────────────────┐     ┌──────────────────┐
           │      Redis       │        │ Milvus 2.6.24    │     │ FRIDA-V2-2B      │
           │  router state    │        │ HNSW + BM25 +    │     │ (мультимодальная,│
           │  history         │        │ MAX_SIM_COSINE   │     │  T5-based)       │
           │  embedding cache │        └──────────────────┘     └──────────────────┘
           └──────────────────┘                │
                                                ▼
                                      ┌──────────────────┐
                                      │ bge-reranker-v2- │
                                      │ m3 @ :8002       │
                                      │ (опционально)    │
                                      └──────────────────┘

                                      ┌──────────────────┐
                                      │ llama.cpp        │
                                      │ llama-server     │
                                      │ T-lite-it-2.1-   │
                                      │ GGUF @ :8001     │
                                      │ + tool-calling   │
                                      └──────────────────┘
```

### Поток обработки запроса

1. **Polite check** — «привет», «спасибо» → мгновенный ответ без LLM.
2. **Параллельно**: `retriever` + история из Redis.
3. **Tool-check** — роутер решает, нужен ли инструмент. Исходы:
   - **A.** `tool_calls` → `_tool_flow`: инструменты выполняются, RAG-контекст добавляется **после** `ToolMessage`.
   - **B.** `content` оканчивается на `?` и `< 300` символов → уточнение показывается пользователю, retrieval отменяется, RAG не запускается.
   - **C.** Пустой или не-уточняющий `content` → `_rag_flow` (без «черновика» от роутера).
4. **Router**: dense-эмбеддинг запроса → косинус к центроидам → `pick_collections(top_k=2, min_margin=0.1)`.
5. **Parallel triple hybrid search** в выбранных коллекциях: dense + BM25 + MaxSim (если `query_tokens` доступны). Опциональный внешний реранкер.
6. **Per-collection threshold**: `max(local_max × 0.3, 0.03)` в каждой коллекции.
7. **Merge + dedup по hash + per-source cap = 2**.
8. **Small-to-big expansion** — для broad intent или высокого top-score подтягивает все чанки источника (`chunk_index`-порядок).
9. **Fallback**: если `docs < max(2, N_collections)` — доискивает в остальных коллекциях.
10. **Сборка контекста** — `[Контекст]` из документов, inline-картинки сохраняются (`![Image](url)`).
11. **LLM streaming** через `ChatOpenAI.astream(messages)` → llama.cpp `/v1/chat/completions`.
12. **Attachments** — если LLM выбросила URL картинок из ответа, `attachments`-событие отдаётся как fallback (с фильтром `url in full`).
13. **Save history** в Redis.

---

## 🧰 Технологический стек

| Компонент | Технология | Роль |
|---|---|---|
| **LLM** | [T-lite-it-2.1-GGUF](https://huggingface.co/t-tech/T-lite-it-2.1) через `llama-server` (llama.cpp + hipBLAS) | Генерация ответов + tool-calling |
| **Embeddings** | [FRIDA-Embeddings-V2-2B](https://huggingface.co/ai-forever) | Dense (2048, Matryoshka) + per-token мультивекторы (128) + мультимодальность (текст + изображения) |
| **Reranker** | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) через `sentence-transformers` (опционально) | Cross-encoder re-ranking; выключается при пустом `RERANKER_BASE_URL` |
| **Vector DB** | Milvus 2.6.24 | HNSW (dense) + BM25 (sparse) + `ARRAY<STRUCT>` (MaxSim) |
| **Cache / History** | Redis 7 | Router state, chat history, embedding cache |
| **API** | FastAPI + `sse-starlette` | `/ask/sse`, `/ask/stream`, `/health`, `/index` |
| **UI** | Gradio | Чат-интерфейс с inline-рендером картинок |
| **DOCX-парсинг** | [Docling](https://github.com/DS4SD/docling) | Текст + таблицы + извлечение изображений (сохраняются отдельными PNG) |
| **PDF-парсинг** | `PyPDF2` (только текст) | Legacy-путь; см. *Известные ограничения* |
| **Хранилище изображений** | Локальная ФС (`static/images/`) | Раздаётся FastAPI; абстракция под будущий S3 |
| **GPU** | AMD Instinct MI50 (gfx906) | 2× карты: LLM на GPU0, embed/rerank на GPU1 |
| **Оркестрация** | Docker Compose | 8 контейнеров |
| **CI/CD** | GitHub Actions → Harbor | Сборка образов по тегам |

---

## 🚀 Быстрый старт

### Требования

- Docker 24+ и Docker Compose v2
- AMD GPU с ROCm 6.3+ (для GPU-ускорения LLM / embeddings / reranker)
- ≥ 64 ГБ RAM, ≥ 60 ГБ диска под модели
- Milvus-зависимости: `etcd`, `minio`

### 1. Клонирование

```bash
git clone https://github.com/<your-org>/ai-assistant.git
cd ai-assistant
```

### 2. Скачивание моделей

```bash
mkdir -p /storage/models
# LLM (~5 ГБ в Q4_K_M GGUF)
huggingface-cli download t-tech/T-lite-it-2.1-GGUF \
  --local-dir /storage/models/t-tech/T-lite-it-2.1-GGUF
# Embeddings (FRIDA V2 — мультимодальная, ~5 ГБ)
huggingface-cli download ai-forever/FRIDA-Embeddings-V2-2B \
  --local-dir /storage/models/ai-forever/FRIDA-Embeddings-V2-2B
# Reranker (опционально)
huggingface-cli download BAAI/bge-reranker-v2-m3 \
  --local-dir /storage/models/bge-reranker-v2-m3
```

### 3. Конфигурация `.env`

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

# Reranker (опционально — оставьте пустым для RRFRanker)
RERANKER_BASE_URL=http://YOUR_HOST_IP:8002

# Хранилище изображений (local по умолчанию)
IMAGE_STORAGE_BACKEND=local
STATIC_IMAGES_DIR=static/images
STATIC_IMAGES_URL_PREFIX=/static/images
# STATIC_IMAGES_BASE_URL=http://YOUR_HOST_IP:8008   # для Gradio на другом порту

# Режим: rag | hybrid | llm_only
MODE=hybrid

# JWT
JWT_SECRET=change_me
JWT_ALGO=HS256
```

> URL'ы embeddings/LLM/reranker берутся из `RAGConfig` (часть из env, часть захардкожена в `rag_config.py` — см. *Известные ограничения*).

### 4. Запуск

```bash
docker compose -f docker-compose-frida.yaml up -d
docker compose -f docker-compose-frida.yaml logs -f rag-api
```

Сервисы:

| Сервис | URL |
|---|---|
| RAG API | http://localhost:8008/docs |
| Gradio UI | http://localhost:7860 |
| Embeddings (FRIDA V2) | http://localhost:8000 |
| Reranker | http://localhost:8002 |
| LLM (llama.cpp) | http://localhost:8001 |
| Milvus | http://localhost:19530 |

### 5. Индексация документов

```bash
curl -X POST http://localhost:8008/index \
  -H "Authorization: Bearer <jwt>"
```

Документы в `scraped_data/<collection_name>/`:

```
scraped_data/
├── cameras/
│   └── cameras.md
├── acti_nvr/
│   └── nvr-servers.md
└── it_runbooks_and_reglaments/
    ├── vlan-registry.md
    ├── outlook-setup.docx      ← DOCX со скриншотами поддерживается
    └── policy.md
```

**Поддерживаемые форматы**: `.md`, `.txt`, `.pdf` (только текст), `.docx` (Docling: текст + таблицы + встроенные изображения).

### 6. Проверка

```bash
curl -N "http://localhost:8008/ask/sse?question=какие+камеры+на+2+этаже" \
  -H "Authorization: Bearer <jwt>"
```

---

## 📡 API

### `GET /health`

```json
{
  "status": "ok",
  "checks": {"milvus": "ok", "redis": "ok", "embeddings": "ok", "llm": "ok"},
  "llm_limiter": {
    "max_concurrent": 2, "active": 0, "available_slots": 2,
    "max_queue_wait_s": 30, "max_per_user_per_min": 10
  }
}
```

### `POST /index`

Индексирует все подпапки `DATA_DIR` как отдельные коллекции Milvus.

### `GET /ask/sse`

SSE-стриминг. Требует JWT. `session_id = user_id`.

| `type` | Payload | Когда |
|---|---|---|
| `status` | `text` | «🔍 Ищу информацию...», «🛠️ Выполняю внешний запрос...» |
| `response` | `text` | Кусок ответа LLM |
| `attachments` | `items: [{url, title, source}]` | Fallback для картинок, которые LLM выбросила из ответа |
| `info` | `text` | «Информация не найдена» (rag mode) |
| `error` | `text` | Ошибка генерации |

### `POST /ask/stream`

NDJSON-стриминг для клиентов без SSE.

### `POST /merge-session`

Переносит историю чата из анонимной сессии в пользовательскую после логина.

---

## ⚙️ Ключевые параметры конфигурации

Все параметры в `config/rag_config.py`, переопределяются через `.env` (где помечены).

### Retrieval / routing

| Параметр | По умолчанию | Описание |
|---|---|---|
| `ROUTER_MIN_MARGIN` | `0.1` | Мин. разница между top-1 и top-2 коллекцией |
| `COLLECTION_THRESHOLD_RATIO` | `0.3` | Относительный порог внутри коллекции |
| `COLLECTION_MIN_ABSOLUTE` | `0.03` | Абсолютный пол для отсеивания шумных коллекций |
| `BROAD_INTENT_MIN_SIGNAL` | `0.005` | Noise floor для broad-intent запросов |
| `PER_SOURCE_CAP` | `2` | Не более N чанков с одного файла |
| `K` | `6` | Документов после реранкера |
| `FETCH_K` | `20` | Кандидатов до реранкера |
| `EXPANSION_MODE` | `smart` | `off` / `always` / `smart` |
| `EXPANSION_THRESHOLD` | `0.6` | Порог top-score для разворота источника |
| `MAX_EXPANDED_SOURCES` | `2` | Макс. число источников для разворота |
| `MAX_CHUNKS_PER_SOURCE` | `15` | Safety-cap при вытягивании источника |
| `EXPANSION_SKIP_MAX_MATCHED` | `1` | Не разворачивать при matched ≤ N |
| `EXPANSION_SKIP_SCORE` | `0.9` | и top-score ≥ этого |

### Чанкинг (в токенах FRIDA-V2)

| Параметр | По умолчанию | Описание |
|---|---|---|
| `EMBEDDING_MAX_CHUNK_TOKENS` | `500` | Размер чанка **в токенах FRIDA** |
| `EMBEDDING_CHUNK_OVERLAP_TOKENS` | `80` | Перекрытие в токенах |
| `WHOLE_DOC_MAX_TOKENS` | `1500` | Документы меньше — одним чанком |
| `BM25_BODY_LIMIT` | `1500` | Лимит тела для BM25 (токены) — должен покрывать `WHOLE_DOC` |
| `EMBEDDING_MODEL_PATH` | `/models/.../FRIDA-Embeddings-V2-2B` | Путь для токенизатора (fallback `tiktoken` ×0.75) |

### Embedding / Milvus

| Параметр | По умолчанию | Описание |
|---|---|---|
| `EMBEDDING_DENSE_DIM` | `2048` | Matryoshka: 2048 / 1024 / 512 |
| `EMBEDDING_TOKEN_DIM` | `128` | Размер per-token мультивектора |
| `EMBEDDING_MAX_TOKENS_PER_CHUNK` | `256` | Max capacity `token_vectors` в схеме |
| `RECREATE_COLLECTION` | `True` | Drop + recreate при индексации (на проде `False`) |
| `DROP_ALL_COLLECTIONS` | `True` | Полная очистка при старте (`False` на проде) |

### LLM / контекст

| Параметр | По умолчанию | Описание |
|---|---|---|
| `LLM_MAX_TOKEN` | `2048` | Максимум токенов генерации |
| `LLM_TEMPERATURE` | `0.2` | Низкая температура для фактов |
| `LLM_MAX_CONCURRENT` | `2` | Макс. одновременных стримов |
| `LLM_MAX_QUEUE_WAIT` | `30` | Макс. сек в очереди |
| `LLM_MAX_PER_USER_PER_MIN` | `10` | Per-user sliding window (0 = выкл.) |
| `MAX_CONTEXT_TOKENS` | `11400` | Бюджет контекста LLM |
| `MAX_HISTORY_TOKENS` | `4000` | Бюджет истории для RAG-ветки |
| `MAX_TOOL_HISTORY_TOKENS` | `3500` | Бюджет истории для tool-check |
| `RESERVED_FOR_COMPLETION` | `2048` | Резерв на генерацию (≥ `LLM_MAX_TOKEN`) |
| `MAX_QUESTION_TOKENS` | `2000` | Потолок токенов вопроса |

### Хранилище изображений

| Параметр | По умолчанию | Описание |
|---|---|---|
| `IMAGE_STORAGE_BACKEND` | `local` | `local` / `s3` (заглушка — NotImplementedError) |
| `STATIC_IMAGES_DIR` | `static/images` | Локальная директория для картинок |
| `STATIC_IMAGES_URL_PREFIX` | `/static/images` | URL-префикс, раздаётся FastAPI |
| `STATIC_IMAGES_BASE_URL` | `""` | Префикс для Gradio на другом порту |

### Тюнинг

- **Больше контекста, меньше шума**: `PER_SOURCE_CAP=1`, `COLLECTION_THRESHOLD_RATIO=0.4`
- **Составные вопросы** (камеры + сервер): `ROUTER_MIN_MARGIN=0.15`, `PER_SOURCE_CAP=3`
- **Скорость**: `FETCH_K=10`, `K=5`, `EXPANSION_MODE=off`
- **«Покажи всё»**: `EXPANSION_MODE=always`
- **Отключить reranker**: `RERANKER_BASE_URL=` (пусто) → `RRFRanker(k=60)`

---

## 📝 Формат документов

### Markdown

```markdown
# Заголовок документа
<!-- bm25: ключевые слова синонимы объект подсеть vlan камеры сервер -->

Краткая сводка в 2–3 строки: ключевые факты, IP, ссылки на смежные документы.

## Секция 1
...тело до ~500 токенов...

## Секция 2
...
```

| Элемент | Как оформлять | Зачем |
|---|---|---|
| `# H1` | Один на документ | Идёт в `title` всех чанков |
| `<!-- bm25: ... -->` | 15–25 синонимов, IP | Обогащает BM25; удаляется из тела |
| Вводный абзац | 3–5 ключевых фактов | Отвечает на обзорные вопросы |
| `## H2` | Одна логическая единица | Отдельный чанк |
| Тело | Предпочтительно `- **ключ** — значение` | Избегает рекурсивного дробления |

### DOCX со скриншотами

`.docx` конвертируется через **Docling**: текст + таблицы → Markdown, встроенные изображения → сохраняются отдельными PNG и вставляются обратно как `![Image](url)`.

Картинки хранятся в `static/images/<collection>/<doc>/<hash>_<name>.png` и раздаются по `/static/images/...`.

LLM инструктирована **сохранять `![Image](url)`** в ответе на тех же позициях. Если модель их выбросила — `attachments`-событие отдаёт URL как fallback.

---

## 📂 Структура проекта

```
.
├── api/
│   └── app.py                        # FastAPI: /ask/sse, /index, /health, mount /static
├── config/
│   └── rag_config.py                 # Все параметры через env
├── core/
│   ├── rag_core.py                   # RAGCore — тонкий фасад
│   │
│   ├── orchestration/
│   │   ├── answer_generator.py       # Стриминг: tool-flow + RAG-flow, attachments
│   │   ├── collection_manager.py     # Multi-collection routing + expansion + fallback
│   │   ├── prompt_builder.py         # Сборка контекста + token-aware обрезка
│   │   └── prompt_diagnostics.py     # Раскладка промпта по токенам
│   │
│   ├── models/
│   │   ├── model_provider.py         # Ленивые LLM / embeddings / tool_check_llm
│   │   ├── local_embeddings.py       # FRIDA V2 через httpx (dense + tokens + multimodal)
│   │   └── rate_limiter.py           # Двухуровневый LLM-лимитер
│   │
│   ├── storage/
│   │   ├── milvus_manager.py         # Тройной гибрид + опциональный reranker
│   │   ├── image_storage.py          # ImageStorage ABC + Local + S3-заглушка
│   │   ├── chat_history.py           # RedisChatHistory
│   │   └── embedding_cache.py        # RedisEmbeddingCache
│   │
│   ├── ingestion/
│   │   ├── document_loader.py        # MD/TXT/DOCX loader (Docling), изображения
│   │   ├── document_converter.py     # Обёртка Docling
│   │   ├── splitter.py               # Token-aware Markdown splitter (FRIDA tokens)
│   │   └── document_indexer.py       # load + split + embed + insert в Milvus
│   │
│   ├── tools/
│   │   ├── registry.py               # ALL_TOOLS / TOOL_REGISTRY
│   │   ├── executor.py               # Выполнение + валидация tool-flow
│   │   ├── mail_audit_tool/          # check_mail_logs (SSH + journalctl)
│   │   ├── gateway_tool/             # check_gateway_status (postfix/rspamd/redis)
│   │   ├── exchange_tool/            # get_exchange_mailbox_info (Exchange + AD)
│   │   └── wifi_tool/                # get_wifi_overview (Cisco WLC)
│   │
│   └── common/
│       ├── settings.py               # get_config() — кэшированный RAGConfig
│       ├── text.py                   # count_tokens, count_embed_tokens, hash_text, BM25/markdown
│       ├── auth.py                   # JWT / get_current_user
│       ├── polite_detector.py        # Regex «спасибо / привет»
│       └── eval.py                   # Streaming keyword coverage eval
│
├── ui/
│   └── app.py                        # Gradio UI (inline-картинки + attachments fallback)
├── docker/
│   ├── Dockerfile                    # RAG API
│   ├── Dockerfile.rag-gradio         # Gradio UI
│   ├── Dockerfile.frida-embed        # Сервер FRIDA V2
│   ├── Dockerfile.reranker           # Сервер bge-reranker
│   └── Dockerfile.llama-cpp          # llama-server (hipBLAS) для T-lite-it-2.1-GGUF
├── static/
│   └── images/                       # Извлечённые скриншоты из DOCX/PDF
├── scraped_data/                     # Документы по коллекциям
├── docker-compose-frida.yaml
└── .env.example
```

### Зависимости между слоями

```
rag_core.py  →  orchestration  →  { models, storage, ingestion, tools, common }
                                          ↓
                                       common
```

- `orchestration/` — решения (промпт, источник, инструмент).
- `models/` — единственный слой, который открывает HTTP к LLM / FRIDA.
- `storage/` — единственный слой, работающий с Milvus, Redis, image storage.
- `ingestion/` — офлайн через `/index`.
- `tools/` — self-contained plugin-поверхность.
- `common/` — stateless-хелперы.

---

## 🔧 Развёртывание

### Dockerfile для llama.cpp (hipBLAS)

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

GitHub Actions собирает и пушит образы в Harbor по тегам `v*`:

- `ai-assistant/rag` — основное API + UI
- `ai-assistant/reranker` — reranker
- `ai-assistant/llama-cpp` — llama-server

### Переиндексация с нуля

```bash
# Удаляет все коллекции и состояние роутера в Redis
DROP_ALL_COLLECTIONS=true docker compose -f docker-compose-frida.yaml up -d --force-recreate rag-api
# После завершения — вернуть флаг в false в .env
```

---

## ⚠️ Известные ограничения

1. **PDF — только текст** — `PyPDF2` даёт плоский текст без таблиц. Для PDF с таблицами/картинками — конвертируйте в `.docx` или `.md`, либо расширьте `document_loader.py` до Docling (он уже настроен в `document_converter.py`).
2. **Fallback токенизатора** — если `EMBEDDING_MODEL_PATH` / `LLM_MODEL_TOKENIZER_PATH` не указывают на папку с `tokenizer.json`, используется `tiktoken` с калибровкой ×0.75 под русский. Точность подсчёта ~±10%. Фикс: убедитесь, что `tokenizer.json` есть в папке модели.
3. **`*_BASE_URL` частично захардкожены** — часть URL живёт в `config/rag_config.py` и не читается из env. Переопределяйте через env (где помечено) или подкласс.
4. **S3-хранилище — заглушка** — `S3ImageStorage` бросает `NotImplementedError`. При multi-instance деплое реализуйте (~20 строк на boto3).
5. **Реранкер опционален, но рекомендуется** — без него Milvus использует `RRFRanker(k=60)`, который сливает dense + BM25 + MaxSim. Для большинства запросов этого достаточно; cross-encoder улучшает качество на неоднозначных.
6. **Tool registry минимален** — 4 активных инструмента (`check_mail_logs`, `check_gateway_status`, `get_exchange_mailbox_info`, `get_wifi_overview`). Добавление нового — только его описание в `registry.py`, универсальный tool-check prompt его подхватит.
7. **`content` роутера отбрасывается** — если tool-check вернул непустой `content` вместе с `tool_calls`, он отбрасывается (остаются только `tool_calls`). Препятствует «черновику» от роутера отравлять RAG-промпт.
8. **Уточнения в tool-check** — `content` с `?` (короткий) для неоднозначного домена/субъекта. Показывается пользователю; продолжение Q&A — через историю. Не реализовано: авто-перезапуск после ответа пользователя (потребуется явное состояние «продолжить»).

---

## 🧪 Тестирование

```bash
# E2E через SSE
curl -N "http://localhost:8008/ask/sse?question=покажи+все+камеры+первого+этажа" \
  -H "Authorization: Bearer <jwt>"

# Health
curl http://localhost:8008/health

# Проверка токенов чанка (в логах индексации):
#   "Коллекция cameras: chunks=1, avg_tokens=433.0, min_tokens=433, max_tokens=433"
#   "split_by_headers: 1 документов → 1 чанков (avg_tokens=433.0, max_tokens=433)"
```

---

## 📊 Метрики производительности

Замеры на MI50 (32 ГБ):

| Стадия | Время |
|---|---|
| Router | ~5–10 мс |
| Hybrid search (dense + BM25 + MaxSim, 1 коллекция) | ~150–300 мс |
| Reranker (30 пар, fp16) | ~140 мс |
| Context build | ~5 мс |
| Первый токен LLM | ~500–700 мс |
| Полный RAG-ответ (~150 токенов) | ~2.5 с |
| Полный составной ответ (2 коллекции, tool + RAG) | ~3.5–5 с |

---

## 🤝 Вклад

Pull-request'ы приветствуются. Открывайте issue или PR на GitHub.

1. Форкните репозиторий
2. Создайте feature-ветку (`git checkout -b feature/my-feature`)
3. Закоммитьте изменения (`git commit -am 'Add my feature'`)
4. Запушьте ветку (`git push origin feature/my-feature`)
5. Откройте Pull Request

---

## 📄 Лицензия

*Проект распространяется под лицензией Apache License 2.0. Полный текст — в файле [LICENSE](LICENSE).*

---

## 🙏 Благодарности

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — inference LLM (hipBLAS на ROCm)
- [Milvus](https://milvus.io/) — vector database (HNSW + BM25 + MaxSim)
- [sentence-transformers](https://www.sbert.net/) — reranker
- [Docling](https://github.com/DS4SD/docling) — DOCX/PDF parsing + image extraction
- [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) — `bge-reranker-v2-m3`
- [t-tech](https://huggingface.co/t-tech) — LLM T-lite-it-2.1
- [SberDevices](https://huggingface.co/ai-forever) — FRIDA-Embeddings-V2-2B