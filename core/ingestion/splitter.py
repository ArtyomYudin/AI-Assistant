# core/ingestion/splitter.py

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
import re
from typing import List, Tuple, Optional

from langchain_core.documents import Document
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

from core.common.text import (
    clean_md_content,
    hash_text,
    remove_bm25_comments,
    extract_global_bm25_text,
    count_embed_tokens,
    truncate_text_by_tokens,
)

logger = logging.getLogger(__name__)

HEADERS_TO_SPLIT_ON: List[Tuple[str, str]] = [
    ("#", "Header1"),
    ("##", "Header2"),
    ("###", "Header3"),
    ("####", "Header4"),
]


_IMG_REF_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


class SplitterManager:
    """
    Разбиение документов на чанки для FRIDA-V2.

    Все размеры — в токенах эмбеддинга (FRIDA-V2 токенизатор или tiktoken fallback).
    Стратегия:
      1. Если документ целиком влезает в WHOLE_DOC_MAX_TOKENS — не режем
         (справочники: камеры, порты, VLAN должны быть единым чанком).
      2. Иначе — режем по заголовкам (MarkdownHeaderTextSplitter).
      3. Если секция всё ещё > EMBEDDING_MAX_CHUNK_TOKENS — досекаем
         RecursiveCharacterTextSplitter с length_function=count_embed_tokens.
         Разделители защищают блоки кода ("\n```" первым).
    """

    def __init__(
        self,
        *,
        max_chunk_tokens: int = 500,
        chunk_overlap_tokens: int = 80,
        whole_doc_max_tokens: int = 1500,
        bm25_body_limit_tokens: int = 1500,
        global_bm25_limit_tokens: int = 300,
    ):
        self._max_chunk_tokens = max_chunk_tokens
        self._chunk_overlap_tokens = chunk_overlap_tokens
        self._whole_doc_max_tokens = whole_doc_max_tokens
        self._bm25_body_limit_tokens = bm25_body_limit_tokens
        self._global_bm25_limit_tokens = global_bm25_limit_tokens

        # ВАЖНО: chunk_size/chunk_overlap теперь в ТОКЕНАХ (length_function).
        # Разделители: "\n```" первым — защита блоков кода от разрыва.
        self.recursive = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_tokens,
            chunk_overlap=chunk_overlap_tokens,
            separators=["\n```", "\n\n", "\n", " ", ".", ",", ""],
            length_function=count_embed_tokens,
        )

        # strip_headers=False — заголовки остаются в page_content,
        # чтобы LLM видела структуру секции.
        try:
            self.header = MarkdownHeaderTextSplitter(
                headers_to_split_on=HEADERS_TO_SPLIT_ON,
                strip_headers=False,
            )
        except TypeError:
            logger.warning(
                "MarkdownHeaderTextSplitter не поддерживает strip_headers — "
                "заголовки будут вырезаны из page_content. Используйте langchain>=0.3."
            )
            self.header = MarkdownHeaderTextSplitter(
                headers_to_split_on=HEADERS_TO_SPLIT_ON,
            )


    @staticmethod
    def _first_header(content: str) -> str:
        """Возвращает текст первого заголовка H1/H2 в документе."""
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("#"):
                return line.lstrip("#").strip()
        return ""


    def _make_bm25_text(
        self,
        title: str,
        body: str,
        global_bm25: Optional[str],
    ) -> str:
        """
        Формирует bm25_text: заголовок + global_bm25 + тело (в токенах).
        body обрезается по BM25_BODY_LIMIT в токенах.
        """
        parts: List[str] = []
        if title:
            parts.append(title)
        if global_bm25:
            parts.append(
                truncate_text_by_tokens(global_bm25, self._global_bm25_limit_tokens)
            )
        body = (body or "").strip()
        if body:
            # Убираем markdown-картинки из BM25-текста (остаются в page_content
            # для LLM и _extract_image_refs). URL + хеши — шум для BM25.
            body_for_bm25 = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", body)
            parts.append(
                truncate_text_by_tokens(body_for_bm25, self._bm25_body_limit_tokens)
            )
        return ". ".join(parts)


    @staticmethod
    def _extract_image_refs(text: str) -> List[str]:
        """Возвращает список ref-значений из markdown-картинок в тексте."""
        return _IMG_REF_PATTERN.findall(text or "")


    def _finalize(
        self,
        chunk: Document,
        title: str,
        source: str,
        global_bm25: Optional[str],
        source_image_urls: Optional[List[str]] = None,
    ) -> Document:
        """Заполняет метаданные чанка: title, source, bm25_text."""
        chunk.metadata["title"] = title
        chunk.metadata["source"] = source
        chunk.metadata["bm25_text"] = self._make_bm25_text(
            title=title,
            body=chunk.page_content,
            global_bm25=global_bm25,
        )

        # ── image_urls для этого чанка ──────────────────────────────
        # Ссылки в тексте чанка (markdown) сопоставляем с полным списком
        # картинок документа (doc.metadata["image_urls"]). Если ссылка
        # относительная (artifacts/image_1.png), ищем в списке по basename.
        import os
        full_urls = source_image_urls or []
        chunk_refs = self._extract_image_refs(chunk.page_content)
        chunk_urls: List[str] = []
        for ref in chunk_refs:
            ref_basename = os.path.basename(ref)
            # Ищем в полном списке: по basename — чтобы работало независимо
            # от того, как Docling записал ссылку (artifacts/image_1.png
            # vs ./artifacts/image_1.png vs image_1.png).
            found = next(
                (u for u in full_urls if os.path.basename(u) == ref_basename),
                None,
            )
            if found and found not in chunk_urls:
                chunk_urls.append(found)

        chunk.metadata["image_urls"] = chunk_urls

        logger.debug(
            "_finalize: chunk refs=%s, full_urls=%d, chunk_urls=%d",
            chunk_refs[:2], len(full_urls), len(chunk_urls),
        )

        return chunk


    def split_by_headers(self, documents: List[Document]) -> List[Document]:
        if not documents:
            return []

        chunks: List[Document] = []

        for doc in documents:
            raw_content = doc.page_content
            source = doc.metadata.get("source", "N/A")
            source_image_urls = doc.metadata.get("image_urls", []) or []

            global_bm25 = extract_global_bm25_text(raw_content)
            content_wo_bm25 = remove_bm25_comments(raw_content)
            content = clean_md_content(content_wo_bm25)
            if not content:
                continue

            total_tokens = count_embed_tokens(content)

            # ── WHOLE_DOC: документ целиком влезает — не режем ──────
            if total_tokens <= self._whole_doc_max_tokens:
                title = doc.metadata.get("title") or self._first_header(content)
                chunk = Document(page_content=content, metadata=dict(doc.metadata))
                self._finalize(chunk, title, source, global_bm25, source_image_urls=source_image_urls)
                chunks.append(chunk)
                logger.debug(
                    "Документ %s (%d tok) сохранён одним чанком: %r",
                    source, total_tokens, title,
                )
                continue

            # ── Режем по заголовкам ─────────────────────────────────
            try:
                header_docs = self.header.split_text(content)
            except Exception as e:
                logger.warning("Ошибка разбиения по заголовкам: %s", e)
                header_docs = [Document(page_content=content, metadata={})]

            for h_doc in header_docs:
                headers = [
                    h_doc.metadata.get(k)
                    for _, k in HEADERS_TO_SPLIT_ON
                    if k in h_doc.metadata
                ]
                title = (
                    " > ".join(filter(None, headers))
                    if headers
                    else doc.metadata.get("title", "")
                )

                section_tokens = count_embed_tokens(h_doc.page_content)

                if section_tokens > self._max_chunk_tokens:
                    # Досекаем по токенам с защитой кода
                    try:
                        subs = self.recursive.split_documents([h_doc])
                        for s in subs:
                            chunks.append(
                                self._finalize(
                                    s, title, source, global_bm25,
                                    source_image_urls=source_image_urls,  # ← добавить
                                )
                            )
                    except Exception as e:
                        logger.warning("Ошибка рекурсивного разбиения: %s", e)
                        chunks.append(
                            self._finalize(h_doc, title, source, global_bm25, source_image_urls=source_image_urls)
                        )
                else:
                    chunks.append(self._finalize(h_doc, title, source, global_bm25, source_image_urls=source_image_urls))

        for c in chunks:
            c.metadata["hash"] = hash_text(c.page_content)

        logger.info(
            "split_by_headers: %d документов → %d чанков "
            "(avg_tokens=%.1f, max_tokens=%d)",
            len(documents),
            len(chunks),
            (
                sum(count_embed_tokens(c.page_content) for c in chunks) / len(chunks)
                if chunks else 0.0
            ),
            max((count_embed_tokens(c.page_content) for c in chunks), default=0),
        )

        return chunks