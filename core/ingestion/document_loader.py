# core/infestion/document_loader.py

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

import hashlib
import html
import logging
import pathlib
import re
import tempfile
from typing import List, Optional

import PyPDF2
from langchain_core.documents import Document

from core.common.text import count_embed_tokens
from core.ingestion.document_converter import create_universal_converter
from core.storage.image_storage import ImageStorage, create_image_storage

logger = logging.getLogger(__name__)

_IMG_REF_PATTERN = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _load_docx_via_docling(
    path: pathlib.Path,
    source_root: pathlib.Path,
    storage: ImageStorage,
) -> Optional[Document]:
    """
    DOCX → Markdown через Docling, картинки через ImageStorage.

    Возвращает Document с:
      - page_content = markdown, ссылки на картинки переписаны на URL хранилища
      - metadata["image_urls"] = список URL в порядке появления в тексте
    """
    try:
        conv = create_universal_converter()
    except Exception as e:
        logger.exception("Docling: не удалось создать converter: %s", e)
        return None

    # Промежуточная папка: Docling сохраняет markdown + artifacts/*.png
    with tempfile.TemporaryDirectory(prefix="docling_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        md_path = tmp_dir / f"{path.stem}.md"

        try:
            from docling_core.types.doc.base import ImageRefMode
            result = conv.convert(path)
            result.document.save_as_markdown(
                md_path,
                image_mode=ImageRefMode.REFERENCED,
                include_annotations=True,
            )
        except Exception as e:
            logger.exception("Docling: ошибка конвертации %s: %s", path, e)
            return None

        if not md_path.exists():
            logger.warning("Docling: markdown не создан для %s", path)
            return None

        markdown = md_path.read_text(encoding="utf-8")
        markdown = html.unescape(markdown)

        # Docling пишет ссылки вида ![](artifacts/image_1.png).
        # Найдём все, сохраним байты через storage, перепишем ссылки.
        rel_doc_dir = path.relative_to(source_root).with_suffix("")
        image_urls: List[str] = []

        def _replace(match: re.Match) -> str:
            alt, ref = match.group(1), match.group(2)
            # ref может быть "artifacts/image_1.png" или "./artifacts/image_1.png"
            img_file = (tmp_dir / ref).resolve()
            if not img_file.exists():
                logger.warning("Docling: картинка не найдена: %s", img_file)
                return match.group(0)  # оставить как есть

            # Уникальное имя: basename файла (image_1.png)
            # Путь в storage: <collection_dir>/<doc_stem>/<basename>
            # rel_storage_path = (rel_doc_dir / img_file.name).as_posix()
            name_hash = hashlib.sha1(img_file.name.encode()).hexdigest()[:8]
            rel_storage_path = (rel_doc_dir / f"{name_hash}_{img_file.name}").as_posix()

            try:
                url = storage.save(rel_storage_path, img_file.read_bytes())
            except Exception as e:
                logger.exception("Не удалось сохранить картинку %s: %s", img_file, e)
                return match.group(0)

            if url not in image_urls:
                image_urls.append(url)
            return f"![{alt}]({url})"

        markdown_with_urls = _IMG_REF_PATTERN.sub(_replace, markdown)

        doc = Document(
            page_content=markdown_with_urls,
            metadata={
                "source": str(path.relative_to(source_root)),
                "image_urls": image_urls,
            },
        )
        logger.info(
            "DOCX %s → %d tokens (%d chars), %d изображений (storage=%s)",
            path.name,
            count_embed_tokens(markdown_with_urls),
            len(markdown_with_urls),
            len(image_urls),
            type(storage).__name__,
        )
        return doc


def load_documents_from_directory(
    directory_path: str,
    file_extensions: Optional[List[str]] = None,
) -> List[Document]:
    directory = pathlib.Path(directory_path)
    if file_extensions is None:
        file_extensions = ["*.pdf", "*.docx", "*.txt", "*.md"]
    if not directory.exists():
        logger.warning("Директория %s не существует", directory)
        return []

    # storage создаётся один раз на загрузку — фабрика читает config.
    # Если config недоступен (тесты, скрипты) — берём дефолт "local".
    try:
        from config.rag_config import RAGConfig
        cfg = RAGConfig()
        storage = create_image_storage(cfg)
    except Exception as e:
        logger.warning(
            "Не удалось создать ImageStorage из конфига (%s) — "
            "использую LocalImageStorage(./static/images).", e,
        )
        from core.storage.image_storage import LocalImageStorage
        storage = LocalImageStorage(
            base_dir=directory.parent / "static/images",
            url_prefix="/static/images",
        )

    docs: List[Document] = []

    for ext in file_extensions:
        for path in directory.rglob(f"**/{ext}"):
            try:
                if path.suffix.lower() == ".pdf":
                    with open(path, "rb") as f:
                        reader = PyPDF2.PdfReader(f)
                        text = "\n".join(
                            (p.extract_text() or "") for p in reader.pages
                        ).strip()
                    if text:
                        docs.append(Document(
                            page_content=text,
                            metadata={"source": str(path.relative_to(directory))},
                        ))
                elif path.suffix.lower() == ".docx":
                    doc = _load_docx_via_docling(path, directory, storage)
                    if doc:
                        docs.append(doc)
                else:
                    with open(path, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                    if content:
                        docs.append(Document(
                            page_content=content,
                            metadata={"source": str(path.relative_to(directory))},
                        ))
            except Exception as e:
                logger.exception("Ошибка при загрузке %s: %s", path, e)

    logger.info("Загружено документов: %d", len(docs))
    return docs