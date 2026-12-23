import os
import io
import base64
import asyncio
import logging
from typing import List, Optional, Literal, Union
from contextlib import asynccontextmanager

import torch
from PIL import Image
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# --- Конфигурация ---
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "ai-forever/FRIDA-Embeddings-V2-2B")
MODEL_LOCAL_PATH = f"/models/{MODEL_NAME}"
BATCH_SIZE: int = int(os.environ.get("BATCH_SIZE", 16))
BATCH_TIMEOUT: float = float(os.environ.get("BATCH_TIMEOUT", 0.05))
MAX_SEQ_LENGTH: int = int(os.environ.get("MAX_SEQ_LENGTH", 4096))  # Можно поднять до 32768 при достаточном VRAM
MAX_TOKENS_CAP: int = int(os.environ.get("MAX_TOKENS_CAP", 256))   # Лимит токен-векторов на документ под схему Milvus

# --- Загрузка модели ---
model_path = MODEL_LOCAL_PATH if os.path.exists(MODEL_LOCAL_PATH) else MODEL_NAME
device = "cuda" if torch.cuda.is_available() else "cpu"
# dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
dtype = torch.float16

logger.info(f"Загрузка {model_path} на {device} в {dtype}...")
model = SentenceTransformer(
    model_path,
    device=device,
    model_kwargs={"dtype": dtype} if device == "cuda" else {},
)
model.max_seq_length = MAX_SEQ_LENGTH
model.eval()


# --- Модели API ---
class EmbeddingInputItem(BaseModel):
    text: Optional[str] = None
    title: Optional[str] = None
    image_base64: Optional[str] = None  # Рендер страницы PDF в base64 (PNG/JPEG)


class EmbeddingRequest(BaseModel):
    model: str = MODEL_NAME
    # Принимаем И старый формат ["строка"], И новый [{"text": "..."}]
    input: List[Union[str, EmbeddingInputItem]]
    input_type: Optional[Literal["query", "document"]] = None
    dense_dim: int = Field(default=2048, description="2048, 1024 или 512 (Matryoshka)")
    return_tokens: bool = True


class EmbeddingDataItem(BaseModel):
    dense: List[float]
    tokens: Optional[List[List[float]]] = None


class EmbeddingResponse(BaseModel):
    data: List[EmbeddingDataItem]


# --- Очередь для батчинга ---
queue: asyncio.Queue = asyncio.Queue()


class BatchItem:
    def __init__(self, payload, input_type: str, dense_dim: int, return_tokens: bool):
        self.payload = payload  # str или PIL.Image.Image
        self.input_type = input_type
        self.dense_dim = dense_dim
        self.return_tokens = return_tokens
        self.future: asyncio.Future = asyncio.get_running_loop().create_future()


def _prepare_payload(item: EmbeddingInputItem, input_type: str):
    """Формирует вход под конвенцию FRIDA V2 (картинка или текст с title)."""
    if item.image_base64:
        img_bytes = base64.b64decode(item.image_base64)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB")

    text = item.text or ""
    if input_type == "document" and item.title:
        return f"title: {item.title} | text: {text}"
    return text


def _pool_tokens(tokens: torch.Tensor, max_tokens: int) -> torch.Tensor:
    """Равномерное сжатие токен-векторов до max_tokens (если документ длинный) с L2-нормировкой."""
    if tokens.shape[0] <= max_tokens:
        return tokens
    # Простой и быстрый адаптивный пулинг вдоль последовательности
    pooled = torch.nn.functional.adaptive_avg_pool1d(
        tokens.transpose(0, 1).unsqueeze(0), output_size=max_tokens
    ).squeeze(0).transpose(0, 1)
    return torch.nn.functional.normalize(pooled, p=2, dim=-1)


def _run_inference_batch(items: List[BatchItem]):
    """Синхронный инференс батча (вызывается в thread pool, чтобы не блокировать event loop)."""
    # Разделяем батч на queries и documents (у них разные промпты в модели)
    for mode in ("query", "document"):
        sub_items = [it for it in items if it.input_type == mode]
        if not sub_items:
            continue

        payloads = [it.payload for it in sub_items]
        encode_fn = model.encode_query if mode == "query" else model.encode_document

        with torch.no_grad():
            outputs = encode_fn(
                payloads,
                batch_size=len(payloads),
                output_value=None,  # Возвращает dict: sentence_embedding, multivector_embeddings, attention_mask
                convert_to_tensor=True,
                show_progress_bar=False,
            )

        for it, out in zip(sub_items, outputs):
            # 1. Dense вектор + Matryoshka обрезание + повторная L2-нормировка
            dense = out["sentence_embedding"][: it.dense_dim].float()
            dense = torch.nn.functional.normalize(dense, p=2, dim=-1).cpu().tolist()

            # 2. Token-векторы (снимаем padding по attention_mask)
            tokens_list = None
            if it.return_tokens and "multivector_embeddings" in out:
                mask = out["attention_mask"].bool()
                valid_tokens = out["multivector_embeddings"][mask].float()
                if mode == "document":
                    valid_tokens = _pool_tokens(valid_tokens, MAX_TOKENS_CAP)
                tokens_list = valid_tokens.cpu().tolist()

            res = EmbeddingDataItem(dense=dense, tokens=tokens_list)
            it.future.get_loop().call_soon_threadsafe(it.future.set_result, res)


def _normalize_input(raw_item: Union[str, EmbeddingInputItem], default_type: Optional[str]):
    """
    Приводит старый формат ["search_query: текст"] и новый формат к единому виду.
    """
    if isinstance(raw_item, str):
        text = raw_item
        detected_type = default_type or "document"

        # Если старый клиент приклеил префиксы от первой FRIDA — аккуратно убираем их
        if text.startswith("search_query:"):
            text = text[len("search_query:"):].strip()
            detected_type = default_type or "query"
        elif text.startswith("search_document:"):
            text = text[len("search_document:"):].strip()
            detected_type = default_type or "document"

        return text, detected_type

    # Новый формат (объект EmbeddingInputItem)
    detected_type = default_type or "document"
    if raw_item.image_base64:
        img_bytes = base64.b64decode(raw_item.image_base64)
        return Image.open(io.BytesIO(img_bytes)).convert("RGB"), detected_type

    text = raw_item.text or ""
    if detected_type == "document" and raw_item.title:
        return f"title: {raw_item.title} | text: {text}", detected_type
    return text, detected_type


async def batch_worker():
    """Фоновый воркер для сбора батчей."""
    loop = asyncio.get_running_loop()
    while True:
        batch: List[BatchItem] = []
        item = await queue.get()
        batch.append(item)

        try:
            while len(batch) < BATCH_SIZE:
                item = await asyncio.wait_for(queue.get(), timeout=BATCH_TIMEOUT)
                batch.append(item)
        except asyncio.TimeoutError:
            pass

        try:
            # Выносим тяжелый GPU-инференс в отдельный поток, чтобы FastAPI не зависал на сетевых запросах
            await loop.run_in_executor(None, _run_inference_batch, batch)
        except Exception as e:
            logger.exception("Ошибка при батч-инференсе FRIDA V2: %s", e)
            for it in batch:
                if not it.future.done():
                    it.future.set_exception(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker_task = asyncio.create_task(batch_worker())
    # Прогрев модели
    _ = model.encode_query(["warmup"], show_progress_bar=False)
    logger.info("FRIDA-Embeddings-V2-2B API запущен и прогрет")
    yield
    worker_task.cancel()


app = FastAPI(title="FRIDA V2 Multimodal Embeddings API", lifespan=lifespan)


@app.post("/v1/embeddings")
async def get_embeddings(request: EmbeddingRequest):
    tasks = []
    # Проверяем, был ли запрос в старом строковом формате
    is_legacy_format = len(request.input) > 0 and isinstance(request.input[0], str)

    for raw_item in request.input:
        payload, mode = _normalize_input(raw_item, request.input_type)
        batch_item = BatchItem(
            payload=payload,
            input_type=mode,
            dense_dim=request.dense_dim,
            return_tokens=False if is_legacy_format else request.return_tokens,
        )
        await queue.put(batch_item)
        tasks.append(batch_item.future)

    results = await asyncio.gather(*tasks)

    # Если запрос пришел от старого клиента (строками) — отдаем старый формат {"data": [[...]]}
    if is_legacy_format:
        return {"data": [item.dense for item in results]}

    return EmbeddingResponse(data=results)