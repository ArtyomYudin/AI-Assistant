# core/storage/milvus_manager.ry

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
from typing import Any, Dict, Iterable, List, Optional

from langchain_core.documents import Document
from pymilvus import MilvusClient, AnnSearchRequest, DataType, Function, FunctionType, MilvusException, RRFRanker
from pymilvus.client.types import LoadState

from pymilvus.client.embedding_list import EmbeddingList

from config.rag_config import RAGConfig
from core.common.text import hash_text, remove_stopwords_russian, parse_image_urls

logger = logging.getLogger(__name__)

class MilvusManager:
    """
    Класс-менеджер для работы с Milvus (векторной БД).
    Поддерживает:
      - Создание коллекции с нужной схемой
      - Индексацию документов
      - Проверку дубликатов
      - Гибридный поиск (dense + sparse)
      - Использование reranker-а (например, vLLM)
    """
    def __init__(self, uri: str, collection_name: str, recreate: bool = False):
        """
         :param uri: адрес подключения к Milvus
         :param collection_name: название коллекции
         :param recreate: если True — пересоздать коллекцию (удалить старую)
        """
        from pymilvus import AsyncMilvusClient
        self.client = AsyncMilvusClient(uri=uri)
        self.collection_name = collection_name
        self._recreate = recreate
        # Кэш имён полей коллекций: {collection_name: set(field_names)}
        self._schema_cache: Dict[str, set] = {}
        # Кэш существования коллекций: {collection_name: bool}
        self._collection_exists_cache: Dict[str, bool] = {}


    async def close(self) -> None:
        """Закрытие соединения с Milvus (если клиент поддерживает close)."""
        if hasattr(self.client, "close"):
            try:
                await self.client.close()
            except (MilvusException, ConnectionError) as e:
                logger.warning("Ошибка при закрытии Milvus: %s", e)
            except Exception as e:
                logger.error("Неожиданная ошибка при закрытии Milvus: %s", e)
                raise
            finally:
                self.clear_caches()


    def _extract_score(self, hit: Any) -> float:
        """
        Извлекает score из Hit-объекта pymilvus.
        Для hybrid_search с reranker score лежит в .distance (pymilvus 2.4+)
        или в .score (некоторые версии). Для dict-представления — по ключам.
        """
        # Сначала пробуем .score (может быть в новых версиях)
        v = getattr(hit, "score", None)
        if v is not None:
            return float(v)
        # Потом .distance (основное поле для hybrid_search)
        v = getattr(hit, "distance", None)
        if v is not None:
            return float(v)
        # Fallback для dict
        if isinstance(hit, dict):
            for key in ("score", "distance"):
                if key in hit and hit[key] is not None:
                    return float(hit[key])
        return 0.0


    async def _get_field_names(self, collection_name: str) -> set:
        """
        Возвращает множество имён полей коллекции.
        Кэширует результат на время жизни MilvusManager, чтобы не дёргать
        describe_collection на каждый поисковый запрос.

        При ошибке RPC возвращает пустое множество — вызывающий код трактует
        это как «поля нет» и пропускает соответствующую модальность.
        """
        cached = self._schema_cache.get(collection_name)
        if cached is not None:
            return cached

        try:
            desc = await self.client.describe_collection(collection_name)
            field_names = {f["name"] for f in desc.get("fields", [])}
        except Exception as e:
            logger.debug(
                "describe_collection(%s) failed: %s — кэширую пустое множество",
                collection_name, e,
            )
            field_names = set()

        self._schema_cache[collection_name] = field_names
        return field_names


    # async def create_collection_if_needed(self, dense_dim: int) -> None:
    #     """
    #     Создание коллекции в Milvus, если её ещё нет.
    #     Если recreate=True, то удаляется старая коллекция.
    #     В схему добавляются:
    #         - текст
    #         - источник
    #         - hash (для проверки дубликатов)
    #         - dense-вектор (для семантического поиска)
    #         - sparse-вектор (BM25 для поиска по ключевым словам)
    #     """
    #     if await self.client.has_collection(self.collection_name):
    #         if self._recreate:
    #             logger.info("Удаление существующей коллекции %s", self.collection_name)
    #             await self.client.drop_collection(self.collection_name)
    #         else:
    #             logger.info("Используется существующая коллекция %s", self.collection_name)
    #             return
    #
    #     # Создание схемы коллекции
    #     schema = self.client.create_schema(auto_id=True, description="CentrInform RAG")
    #     schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
    #     schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535, enable_analyzer=True) # чисто тело
    #     schema.add_field(field_name="text_full", datatype=DataType.VARCHAR, max_length=65535, enable_analyzer=True)  # title + тело
    #     schema.add_field(field_name="bm25_text", datatype=DataType.VARCHAR, max_length=65535, enable_analyzer=True)
    #     schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
    #     schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=512)
    #     schema.add_field(field_name="hash", datatype=DataType.VARCHAR, max_length=64)
    #     schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dense_dim)
    #     schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
    #     schema.add_field(field_name="chunk_index", datatype=DataType.INT64, default_value=0)
    #
    #     # Добавляем BM25 для sparse-вектора (по text_full)
    #     schema.add_function(Function(
    #         name = "text_bm25_emb",
    #         # input_field_names = ["text_full"],
    #         input_field_names=["bm25_text"],
    #         output_field_names = ["sparse_vector"],
    #         function_type = FunctionType.BM25,
    #     ))
    #
    #     # Индексы
    #     index_params = self.client.prepare_index_params()
    #     index_params.add_index(
    #         field_name = "dense_vector",
    #         index_type = "HNSW",
    #         metric_type = "COSINE",
    #         params = {"M": 16, "efConstruction": 200}
    #     )
    #     index_params.add_index(
    #         field_name = "sparse_vector",
    #         index_type = "SPARSE_INVERTED_INDEX",
    #         metric_type = "BM25",
    #         params={
    #             "bm25_k1": 1.6,
    #             "bm25_b": 0.75,  # 0.0 отключаем нормализацию по длине
    #         }
    #     )
    #
    #     await self.client.create_collection(self.collection_name, schema = schema, index_params = index_params)
    #     logger.info("Коллекция %s создана (dense_dim=%d)", self.collection_name, dense_dim)


    async def collection_exists(self, collection_name: str) -> bool:
        """
        Кэшированный has_collection. Используется в горячем пути поиска
        (_search_in_collections), где один лишний RPC на коллекцию × N
        коллекций × Q запросов/сек — заметная нагрузка.

        Инвалидируется через drop_collection() / create_collection_if_needed()
        / clear_caches(). При внешних изменениях коллекций (другой процесс)
        вызывающий код должен позвать clear_caches().
        """
        cached = self._collection_exists_cache.get(collection_name)
        if cached is not None:
            return cached
        try:
            exists = await self.client.has_collection(collection_name)
        except Exception as e:
            logger.debug("has_collection(%s) failed: %s", collection_name, e)
            return False
        self._collection_exists_cache[collection_name] = exists
        return exists


    async def drop_collection(self, collection_name: str) -> None:
        """
        Удаляет коллекцию и сбрасывает её кэши (schema + exists).
        """
        await self.client.drop_collection(collection_name)
        self.clear_caches(collection_name)


    def clear_caches(self, collection_name: Optional[str] = None) -> None:
        """
        Сброс кэшей. Без аргумента — для всех коллекций.
        С аргументом — только для указанной.

        Вызывать после внешних изменений коллекций (например,
        _drop_all_collections в CollectionManager, если он не использует
        drop_collection()).
        """
        if collection_name is None:
            self._schema_cache.clear()
            self._collection_exists_cache.clear()
        else:
            self._schema_cache.pop(collection_name, None)
            self._collection_exists_cache.pop(collection_name, None)


    async def create_collection_if_needed(
            self,
            dense_dim: int,
            token_dim: int,
            max_tokens_per_chunk: int,
    ) -> None:
        """
        Создаёт коллекцию с параметрами, переданными вызывающим.
        Обязательные аргументы — сознательно: значения должны приходить
        из RAGConfig (EMBEDDING_DENSE_DIM / EMBEDDING_TOKEN_DIM /
        EMBEDDING_MAX_TOKENS_PER_CHUNK) или от embeddings API (dense_dim).
        """
        if await self.client.has_collection(self.collection_name):
            if self._recreate:
                logger.info("Удаление существующей коллекции %s", self.collection_name)
                await self.client.drop_collection(self.collection_name)
                self.clear_caches(self.collection_name)
            else:
                logger.info("Используется существующая коллекция %s", self.collection_name)
                # Явно фиксируем в кэше — мы только что проверили сырым RPC
                self._collection_exists_cache[self.collection_name] = True
                return

        # 1. Создание основной схемы
        schema = self.client.create_schema(auto_id=True, description="CentrInform RAG (FRIDA V2)")
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535, enable_analyzer=True)
        schema.add_field(field_name="text_full", datatype=DataType.VARCHAR, max_length=65535, enable_analyzer=True)
        schema.add_field(field_name="bm25_text", datatype=DataType.VARCHAR, max_length=65535, enable_analyzer=True)
        schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="image_url", datatype=DataType.VARCHAR, max_length=1024, default_value="")
        schema.add_field(field_name="hash", datatype=DataType.VARCHAR, max_length=64)
        schema.add_field(field_name="chunk_index", datatype=DataType.INT64, default_value=0)

        # Векторные поля
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dense_dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        # 2. Мультивекторное поле для FRIDA V2 (Array of Structs)
        # token_struct_schema = self.client.create_struct_field_schema()
        try:
            token_struct_schema = self.client.create_struct_field_schema()
        except AttributeError:
            logger.warning(
                "AsyncMilvusClient не имеет create_struct_field_schema — "
                "использую MilvusClient.create_struct_field_schema()"
            )
            token_struct_schema = MilvusClient.create_struct_field_schema()

        token_struct_schema.add_field(
            field_name="emb",
            datatype=DataType.FLOAT_VECTOR,
            dim=token_dim
        )
        schema.add_field(
            field_name="token_vectors",
            datatype=DataType.ARRAY,
            element_type=DataType.STRUCT,
            struct_schema=token_struct_schema,
            max_capacity=max_tokens_per_chunk,
        )

        # 3. Функция BM25 (оставляем без изменений)
        schema.add_function(Function(
            name="text_bm25_emb",
            input_field_names=["bm25_text"],
            output_field_names=["sparse_vector"],
            function_type=FunctionType.BM25,
        ))

        # 4. Настройка индексов
        index_params = self.client.prepare_index_params()

        index_params.add_index(
            field_name="dense_vector",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200}
        )

        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="BM25",
            params={
                "bm25_k1": 1.6,
                "bm25_b": 0.75,
            }
        )

        # Индекс для мультивекторов (синтаксис field_name[struct_field])
        index_params.add_index(
            field_name="token_vectors[emb]",
            index_type="HNSW",
            metric_type="MAX_SIM_COSINE",
            params={"M": 16, "efConstruction": 200}
        )

        await self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params
        )
        self.clear_caches(self.collection_name)
        self._collection_exists_cache[self.collection_name] = True
        logger.info(
            "Коллекция %s создана (dense_dim=%d, token_dim=%d)",
            self.collection_name, dense_dim, token_dim
        )


    async def ensure_collection_loaded(self, collection_name: str) -> None:
        """
        Проверка, загружена ли коллекция в память. Если нет загружаем
        """
        try:
            state_response = await self.client.get_load_state(collection_name)
            state = (
                state_response.get("state")
                if isinstance(state_response, dict)
                else state_response
            )
            if state != LoadState.Loaded:
                await self.client.load_collection(collection_name)
                logger.info("Коллекция %s успешно загружена", collection_name)
            else:
                logger.info("Коллекция %s уже загружена", collection_name)
        except Exception as e:
            logger.error("Ошибка при загрузке коллекции %s: %s", collection_name, str(e))


    async def is_duplicate_hash(self, h: str) -> bool:
        """
        Проверка, есть ли документ с данным hash в коллекции.
        :param h: hash текста
        :return: True если уже существует
        """
        try:
            res = await self.client.query(
                collection_name = self.collection_name,
                filter = f"hash == '{h}'",
                output_fields = ["id"],
                limit = 1
            )
            return isinstance(res, list) and len(res) > 0
        except Exception as e:
            logger.warning("Ошибка при проверке дубликата: %s", e)
            return False

    async def ensure_not_duplicate_rows(self, rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Фильтрует список документов, убирая дубликаты по hash.
        :param rows: документы в формате dict
        :return: только уникальные документы
        """
        unique: List[Dict[str, Any]] = []
        for row in rows:
            h = row.get("hash") or hash_text(row.get("text", ""))
            if not await self.is_duplicate_hash(h):
                row["hash"] = h
                unique.append(row)
        return unique

    def filter_documents(
            self,
            docs: List[Document],
            query: str,
            score_threshold: float = 0.3,
    ) -> List[Document]:
        """
        Оставляет документы с score >= score_threshold.
        Для bge-reranker-v2-m3: чем выше score, тем релевантнее.
        Пустой результат — валидный результат (значит, нет релевантных документов).
        """
        if not docs:
            return []

        # Безопасное логирование запроса (даже если query окажется None или короче 80 символов)
        query_preview = (query[:80] + '...') if query and len(query) > 80 else (query or '')

        # Формируем детальную информацию по каждому документу для логирования
        doc_details = []
        for d in docs:
            score = round(d.metadata.get('score', 0.0), 4)

            # Берем ID документа, если его нет — обрезаем начало текста для идентификации
            doc_id = d.id if hasattr(d, 'id') and d.id else d.metadata.get('id')
            if not doc_id:
                content = getattr(d, 'page_content', '') or getattr(d, 'text', '')
                doc_id = f"Text({content[:40]}...)" if content else "UnknownDoc"

            doc_details.append(f"[{doc_id}]: {score}")

        # Логируем общую информацию и детали по каждому документу
        logger.info(
            "filter_documents: query=%r, threshold=%.2f, doc_scores=[%s]",
            query_preview, score_threshold, ", ".join(doc_details)
        )

        # Фильтрация
        filtered = [d for d in docs if d.metadata.get('score', 0.0) >= score_threshold]

        logger.info(
            "filter_documents: docs_before=%d, docs_after=%d",
            len(docs), len(filtered)
        )

        return filtered  # ← без fallback


    # async def insert_records(self, rows: List[Dict[str, Any]]) -> int:
    #     """
    #     Вставка записей в Milvus.
    #     :param rows: список документов
    #     :return: число успешно вставленных документов
    #     """
    #     if not rows:
    #         return 0
    #     try:
    #         for row in rows:
    #             # text_full = title + body, БЕЗ дубля
    #             title = row.get("title", "") or ""
    #             body = row.get("text", "") or ""
    #             if title and not body.startswith(title):
    #                 row["text_full"] = f"{title}. {body}".strip(". ")
    #             else:
    #                 row["text_full"] = body
    #         await self.client.insert(self.collection_name, rows)
    #         await self.client.flush(collection_name=self.collection_name)
    #         return len(rows)
    #     except Exception as e:
    #         logger.exception("Ошибка при вставке батча: %s", e)
    #         return 0
    #
    #
    # async def hybrid_search(self,
    #                         query_text: str,
    #                         query_dense: List[float],
    #                         fetch_k: int,
    #                         top_k: int,
    #                         collection_name: str = "",
    #                         reranker_endpoint: str = "",
    #                         apply_filter: bool = True,
    #                         score_threshold: float = 0.3,        # ← НОВОЕ (вынести из хардкода)
    #                         ) -> List[Document]:
    #     """
    #     Гибридный поиск: dense + sparse + (опционально) reranker.
    #     :param query_text: исходный текстовый запрос
    #     :param query_dense: вектор эмбеддинга запроса
    #     :param fetch_k: сколько кандидатов брать до rerank
    #     :param top_k: сколько вернуть в ответе
    #     :param collection_name: имя коллекции
    #     :param reranker_endpoint: если указан — использовать reranker (например, vLLM)
    #     :return: список документов LangChain Document
    #     """
    #     try:
    #         # Поиск по dense-вектору
    #         req_dense = AnnSearchRequest(
    #             data = [query_dense],
    #             anns_field = "dense_vector",
    #             limit = fetch_k,
    #             param = {"ef": 100}
    #         )
    #
    #         # Поиск по sparse-вектору (BM25)
    #         # query_for_sparse = remove_stopwords_russian(query_text) # удаление стоп-слов
    #         req_sparse = AnnSearchRequest(
    #             data=[query_text],
    #             anns_field = "sparse_vector",
    #             limit = fetch_k,
    #             param = {"drop_ratio_search": 0.2}
    #         )
    #
    #         # Подключаем reranker, если указан endpoint
    #         ranker = None
    #         if reranker_endpoint:
    #             ranker = Function(
    #                 name = "vllm_semantic_ranker",
    #                 input_field_names = ["text_full"],
    #                 function_type = FunctionType.RERANK,
    #                 params = {
    #                     "reranker": "model",
    #                     "provider": "vllm",
    #                     "queries": [query_text],
    #                     "endpoint": reranker_endpoint,
    #                     "maxBatch": 64,
    #                     "truncate_prompt_tokens": 2048
    #                 }
    #             )
    #
    #         # Выполняем гибридный поиск
    #         results = await self.client.hybrid_search(
    #             collection_name = collection_name, #self.collection_name,
    #             reqs = [req_dense, req_sparse],
    #             ranker = ranker,
    #             output_fields = ["text","title", "bm25_text", "source","hash", "chunk_index"],
    #             limit = top_k
    #         )
    #         # ДИАГНОСТИКА — временно
    #         _hits_count = sum(len(hits) for hits in results)
    #         logger.info(
    #             "hybrid_search: collection=%s fetch_k=%d top_k=%d reranker=%s → hits=%d",
    #             collection_name, fetch_k, top_k,
    #             "on" if reranker_endpoint else "off",
    #             _hits_count,
    #         )
    #
    #         # Преобразуем результаты в LangChain Document
    #         docs: List[Document] = []
    #         for hits in results:  # для каждой query
    #             for res in hits:
    #                 ent = res.get("entity", None) if isinstance(res, dict) else getattr(res, "entity", None)
    #                 if ent:
    #                     docs.append(
    #                         Document(
    #                             page_content = ent.get("text",""),
    #                             metadata = {
    #                                 "title": ent.get("title", ""),
    #                                 "bm25_text": ent.get("bm25_text"),
    #                                 "source": ent.get("source","N/A"),
    #                                 "hash": ent.get("hash",""),
    #                                 "chunk_index": ent.get("chunk_index", 999),
    #                                 "score": self._extract_score(res)
    #                             }
    #                         )
    #                     )
    #
    #         # Применяем порог релевантности (только если попросили)
    #         if apply_filter:
    #             docs = self.filter_documents(docs, query_text, score_threshold=score_threshold)
    #
    #         return docs
    #     except Exception as e:
    #         logger.exception("Ошибка при гибридном поиске: %s", e)
    #         return []


    async def insert_records(self, rows: List[Dict[str, Any]], max_tokens: int = 256) -> int:
        """
        Вставка записей в Milvus 2.6+ (с поддержкой StructArray для token_vectors).
        """
        if not rows:
            return 0
        try:
            for row in rows:
                # 1. Сборка text_full без дубля заголовка
                title = row.get("title", "") or ""
                body = row.get("text", "") or ""
                if title and not body.startswith(title):
                    row["text_full"] = f"{title}. {body}".strip(". ")
                else:
                    row["text_full"] = body

                # 2. Подготовка token_vectors под формат StructArray: [{"emb": [...]}, ...]
                raw_tokens = row.get("token_vectors")
                if raw_tokens is not None and len(raw_tokens) > 0:
                    # Обрезаем до max_capacity схемы, если пулинг не сделал это раньше
                    truncated = raw_tokens[:max_tokens]
                    # Если на вход пришел np.ndarray или список списков — приводим к [{"emb": list}]
                    if isinstance(truncated[0], dict) and "emb" in truncated[0]:
                        row["token_vectors"] = truncated
                    else:
                        row["token_vectors"] = [
                            {"emb": vec.tolist() if hasattr(vec, "tolist") else list(vec)}
                            for vec in truncated
                        ]
                else:
                    # Не передаём поле вовсе — Milvus заполнит пустым ARRAY
                    row.pop("token_vectors", None)

                # Устанавливаем дефолт для image_url, если не передан
                row.setdefault("image_url", "")

            await self.client.insert(self.collection_name, rows)
            await self.client.flush(collection_name=self.collection_name)
            return len(rows)
        except Exception as e:
            logger.exception("Ошибка при вставке батча: %s", e)
            return 0


    async def hybrid_search(
        self,
        query_text: str,
        query_dense: List[float],
        query_tokens: Optional[List[List[float]]] = None,  # НОВОЕ: матрица (M, 128) от FRIDA V2
        fetch_k: int = 30,
        top_k: int = 5,
        collection_name: str = "",
        reranker_endpoint: str = "",
        apply_filter: bool = True,
        score_threshold: float = 0.015,  # Снижен по умолчанию для RRFRanker (для Cosine/Rerank передавайте ~0.3)
    ) -> List[Document]:
        """
        Тройной гибридный поиск: dense + BM25 + MaxSim (token_vectors) + опциональный внешний reranker.
        """
        target_collection = collection_name or self.collection_name
        try:
            reqs = []

            # 1. Поиск по dense-вектору (глобальная семантика)
            req_dense = AnnSearchRequest(
                data=[query_dense],
                anns_field="dense_vector",
                limit=fetch_k,
                param={"ef": 100}
            )
            reqs.append(req_dense)

            # 2. Поиск по sparse-вектору BM25 (точные коды ошибок, IP, команды)
            req_sparse = AnnSearchRequest(
                data=[query_text],
                anns_field="sparse_vector",
                limit=fetch_k,
                param={"drop_ratio_search": 0.2}
            )
            reqs.append(req_sparse)

            # 3. Мультивекторный поиск по token_vectors[emb] (позднее взаимодействие / MaxSim и скриншоты)
            if query_tokens and len(query_tokens) > 0:
                field_names = await self._get_field_names(target_collection)
                has_token_field = "token_vectors" in field_names

                if has_token_field:
                    if EmbeddingList is not None:
                        query_emb_list = EmbeddingList()
                        for vec in query_tokens:
                            query_emb_list.add(
                                vec.tolist() if hasattr(vec, "tolist") else list(vec)
                            )
                        data_payload = [query_emb_list]
                    else:
                        data_payload = [[
                            vec.tolist() if hasattr(vec, "tolist") else list(vec)
                            for vec in query_tokens
                        ]]

                    reqs.append(AnnSearchRequest(
                        data=data_payload,
                        anns_field="token_vectors[emb]",
                        limit=fetch_k,
                        param={
                            "metric_type": "MAX_SIM_COSINE",
                            "params": {"ef": 128, "retrieval_ann_ratio": 3},
                        },
                    ))
                else:
                    logger.warning(
                        "Коллекция %s без поля token_vectors — MaxSim пропущен. "
                        "Переиндексируйте коллекцию.",
                        target_collection,
                    )

            # Выбор ранкера: внешний vLLM reranker ИЛИ нативный RRFRanker
            if reranker_endpoint:
                ranker = Function(
                    name="vllm_semantic_ranker",
                    input_field_names=["text_full"],
                    function_type=FunctionType.RERANK,
                    params={
                        "reranker": "model",
                        "provider": "vllm",
                        "queries": [query_text],
                        "endpoint": reranker_endpoint,
                        "maxBatch": 64,
                        "truncate_prompt_tokens": 2048
                    }
                )
            else:
                # RRFRanker корректно объединяет 2 или 3 модальности с разными шкалами оценок
                ranker = RRFRanker(k=60)

            # Выполняем гибридный поиск
            results = await self.client.hybrid_search(
                collection_name=target_collection,
                reqs=reqs,
                ranker=ranker,
                output_fields=[
                    "text", "title", "bm25_text",
                    "source", "image_url", "hash", "chunk_index"
                ],
                limit=top_k
            )

            _hits_count = sum(len(hits) for hits in results)
            logger.info(
                "hybrid_search: collection=%s modal=%d fetch_k=%d top_k=%d reranker=%s → hits=%d",
                target_collection, len(reqs), fetch_k, top_k,
                "vllm" if reranker_endpoint else "rrf",
                _hits_count,
            )

            # Преобразуем результаты в LangChain Document
            docs: List[Document] = []
            for hits in results:
                for res in hits:
                    ent = res.get("entity") if isinstance(res, dict) else getattr(res, "entity", None)
                    if ent:
                        docs.append(
                            Document(
                                page_content=ent.get("text", ""),
                                metadata={
                                    "title": ent.get("title", ""),
                                    "bm25_text": ent.get("bm25_text"),
                                    "source": ent.get("source", "N/A"),
                                    "image_urls": parse_image_urls(ent.get("image_url", "")),
                                    "hash": ent.get("hash", ""),
                                    "chunk_index": ent.get("chunk_index", 999),
                                    "score": self._extract_score(res),
                                }
                            )
                        )

            if apply_filter:
                docs = self.filter_documents(docs, query_text, score_threshold=score_threshold)

            return docs
        except Exception as e:
            logger.exception("Ошибка при гибридном поиске: %s", e)
            return []
