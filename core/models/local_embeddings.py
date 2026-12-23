# core/models/local_embeddings.py

# Copyright 2025 Artyom Yudin
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from typing import Dict, List, Optional

import httpx
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


class LocalEmbeddings(Embeddings):
    """
    LangChain-совместимый Embeddings для FRIDA-Embeddings-V2-2B.

    API (см. `import os.py` / FastAPI-сервер):
      POST /v1/embeddings
      {
        "model": "...",
        "input": [{"text": "...", "title": "..."} | {"image_base64": "..."} | "..."],
        "input_type": "query" | "document" | null,
        "dense_dim": 2048 | 1024 | 512,
        "return_tokens": true | false
      }

    ВАЖНО: чтобы получить новый формат ответа {dense, tokens} (а не
    legacy-список [[dense], ...]), элементы input ДОЛЖНЫ быть dict'ами
    EmbeddingInputItem, а не строками. Сервер детектит legacy по
    isinstance(input[0], str).

    Методы:
      - embed_query_full / embed_documents_full — новый формат (dense + tokens),
        поддерживает title, dense_dim, input_type.
      - embed_query / embed_documents — LangChain-совместимые (только dense),
        реализованы поверх *_full.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        timeout: int = 60,
        dense_dim: int = 2048,
        return_tokens: bool = True,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.dense_dim = dense_dim
        self.return_tokens = return_tokens
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def aclose(self):
        await self.client.aclose()

    # ── Транспорт ───────────────────────────────────────────────

    async def _post(self, payload: dict) -> dict:
        resp = await self.client.post("/embeddings", json=payload)
        resp.raise_for_status()
        return resp.json()

    # ── Новый API FRIDA V2: dense + tokens ──────────────────────

    async def embed_query_full(
        self,
        text: str,
        dense_dim: Optional[int] = None,
        return_tokens: Optional[bool] = None,
    ) -> Dict[str, object]:
        """
        Один POST с input_type='query'.
        Возвращает {'dense': List[float], 'tokens': Optional[List[List[float]]]}.
        """
        dd = dense_dim if dense_dim is not None else self.dense_dim
        rt = return_tokens if return_tokens is not None else self.return_tokens

        data = await self._post({
            "model": self.model,
            "input": [{"text": text}],     # dict → новый формат ответа
            "input_type": "query",
            "dense_dim": dd,
            "return_tokens": rt,
        })

        # Защита от legacy-ответа (если сервер почему-то получил строку)
        if data.get("data") and isinstance(data["data"][0], list):
            logger.warning(
                "Сервер вернул legacy-формат (list) вместо {dense, tokens}. "
                "Проверьте, что input отправлен как dict."
            )
            return {"dense": data["data"][0], "tokens": None}

        item = data["data"][0]
        return {"dense": item["dense"], "tokens": item.get("tokens")}

    async def embed_documents_full(
        self,
        texts: List[str],
        titles: Optional[List[str]] = None,
        dense_dim: Optional[int] = None,
        return_tokens: Optional[bool] = None,
    ) -> List[Dict[str, object]]:
        """
        Батч-версия для документов. title передаётся в каждом элементе —
        сервер формирует `title: ... | text: ...` и считает dense от них.
        """
        if not texts:
            return []

        if titles is None:
            titles = [""] * len(texts)
        if len(titles) != len(texts):
            raise ValueError("texts и titles должны быть одной длины")

        dd = dense_dim if dense_dim is not None else self.dense_dim
        rt = return_tokens if return_tokens is not None else self.return_tokens

        items = []
        for t, tit in zip(texts, titles):
            if tit:
                items.append({"text": t, "title": tit})
            else:
                items.append({"text": t})

        data = await self._post({
            "model": self.model,
            "input": items,
            "input_type": "document",
            "dense_dim": dd,
            "return_tokens": rt,
        })

        if data.get("data") and isinstance(data["data"][0], list):
            logger.warning(
                "Сервер вернул legacy-формат для documents (%d элементов) — "
                "dense_dim/tokens не применены.",
                len(data["data"]),
            )
            return [{"dense": d, "tokens": None} for d in data["data"]]

        return [
            {"dense": item["dense"], "tokens": item.get("tokens")}
            for item in data["data"]
        ]

    # ── LangChain-совместимый API (только dense) ────────────────
    # Оставлены для совместимости: RAGCore/ModelProvider.warmup,
    # build_collection_embedding в collection_manager и т.д.
    # Они используют query-промпт для обеих операций — это приемлемо
    # для вспомогательных задач (warmup, центроиды), но НЕ для индексации.

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        results = await self.embed_documents_full(
            texts=texts, titles=None, return_tokens=False,
        )
        return [r["dense"] for r in results]

    async def embed_query(self, text: str) -> List[float]:
        result = await self.embed_query_full(text, return_tokens=False)
        return result["dense"]