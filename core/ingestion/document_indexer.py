# core/ingestion/document_indexer.py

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
import json
from typing import List, Optional

from langchain_core.documents import Document

from config.rag_config import RAGConfig
from core.ingestion.document_loader import load_documents_from_directory
from core.storage.milvus_manager import MilvusManager
from core.models.model_provider import ModelProvider
from core.ingestion.splitter import SplitterManager
from core.common.text import count_embed_tokens

logger = logging.getLogger(__name__)


class DocumentIndexer:
    """Загрузка документов и каноничная индексация в коллекцию Milvus."""

    def __init__(
        self,
        config: RAGConfig,
        splitters: SplitterManager,
        models: ModelProvider,
        # milvus: MilvusManager,
    ):
        self.config = config
        self.splitters = splitters
        self.models = models
        # self.milvus = milvus

    def load_documents(self, directory: Optional[str] = None) -> List[Document]:
        directory = directory or self.config.DATA_DIR
        return load_documents_from_directory(directory)

    async def setup_vectorstore(self, documents: List[Document]) -> None:
        total = await self.index_documents(self.config.COLLECTION_NAME, documents)
        if total == 0:
            logger.warning("setup_vectorstore: вставлено 0 фрагментов")

    async def index_documents(
            self,
            collection_name: str,
            documents: List[Document],
    ) -> int:
        """
        Правила (после миграции на FRIDA V2):
          - text          = тело чанка БЕЗ title
          - text_full     = title + body (собирается в MilvusManager.insert_records)
          - dense         = эмбеддинг от (title + body) через input_type='document'
          - token_vectors = мультивектор (M×128), M ≤ MAX_TOKENS_CAP
          - bm25_text     = title + global_bm25 + body[:2500] (готовит сплиттер)
          - image_url     = если у чанка есть рендер страницы PDF
        """
        if not documents:
            return 0

        processed = self.splitters.split_by_headers(documents)

        if not processed:
            logger.warning("Нет чанков после сплиттинга для %s", collection_name)
            return 0

        # ── Диагностика размеров чанков (в токенах FRIDA-V2) ────────
        chunk_token_counts = [count_embed_tokens(d.page_content) for d in processed]
        logger.info(
            "Коллекция %s: chunks=%d, avg_tokens=%.1f, min_tokens=%d, max_tokens=%d",
            collection_name, len(processed),
            sum(chunk_token_counts) / len(chunk_token_counts),
            min(chunk_token_counts),
            max(chunk_token_counts),
        )

        texts = [d.page_content for d in processed]
        titles = [d.metadata.get("title", "") for d in processed]
        bm25_texts = [d.metadata.get("bm25_text", "") for d in processed]
        sources = [d.metadata.get("source", "N/A") for d in processed]
        hashes = [d.metadata.get("hash", "") for d in processed]
        # image_urls = [d.metadata.get("image_url", "") for d in processed]
        image_urls_list = [d.metadata.get("image_urls", []) for d in processed]

        # Полный эмбеддинг: dense + token_vectors, с учётом title
        try:
            full_results = await self.models.embeddings.embed_documents_full(
                texts=texts,
                titles=titles,
                dense_dim=self.config.EMBEDDING_DENSE_DIM,  # ← добавьте поле в RAGConfig
                return_tokens=True,
            )
        except Exception as e:
            logger.exception("Ошибка эмбеддинга для %s: %s", collection_name, e)
            raise

        if not full_results:
            logger.error("Пустой список эмбеддингов для %s", collection_name)
            return 0

        dense_vectors = [r["dense"] for r in full_results]
        token_vectors = [r.get("tokens") or [] for r in full_results]
        dense_dim = len(dense_vectors[0])

        milvus = MilvusManager(
            uri=self.config.MILVUS_URI,
            collection_name=collection_name,
            recreate=self.config.RECREATE_COLLECTION,
        )
        try:
            await milvus.create_collection_if_needed(
                dense_dim=dense_dim,
                token_dim=self.config.EMBEDDING_TOKEN_DIM,  # ← добавьте, дефолт 128
                max_tokens_per_chunk=self.config.EMBEDDING_MAX_TOKENS_PER_CHUNK,  # ← 256
            )


            rows = [
                {
                    "text": t,
                    "title": tit,
                    "bm25_text": bm25,
                    "source": s,
                    "image_url": json.dumps(img, ensure_ascii=False) if img else "",
                    "hash": h,
                    "dense_vector": dv,
                    "token_vectors": tv,  # insert_records приведёт к [{"emb": ...}, ...]
                    "chunk_index": idx,
                }
                for idx, (t, tit, bm25, s, img, h, dv, tv) in enumerate(zip(
                    texts, titles, bm25_texts, sources, image_urls_list,
                    hashes, dense_vectors, token_vectors,
                ))
            ]

            unique = await milvus.ensure_not_duplicate_rows(rows)
            if not unique:
                logger.info("Все фрагменты уже в %s", collection_name)
                return 0

            bs = self.config.INDEX_BATCH_SIZE
            total = 0
            for i in range(0, len(unique), bs):
                total += await milvus.insert_records(
                    unique[i:i + bs],
                    max_tokens=self.config.EMBEDDING_MAX_TOKENS_PER_CHUNK,
                )

            await milvus.client.load_collection(collection_name)
        finally:
            await milvus.close()
        logger.info(
            "Коллекция %s проиндексирована: %d фрагментов (dense_dim=%d, "
            "token_cap=%d, avg_tokens=%.1f)",
            collection_name, total, dense_dim,
            self.config.EMBEDDING_MAX_TOKENS_PER_CHUNK,
            sum(len(tv) for tv in token_vectors) / max(len(token_vectors), 1),
        )
        return total