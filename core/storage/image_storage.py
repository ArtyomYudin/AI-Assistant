# core/storage/image_storage.py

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

"""
Абстракция хранилища изображений.

Сейчас используется LocalImageStorage (файлы на диске, раздача через FastAPI).
Если понадобится масштабирование (несколько инстансов) — реализуйте
S3ImageStorage и переключите IMAGE_STORAGE_BACKEND=s3 в .env.

Интерфейс намеренно минимальный:
  - save(rel_path, data) -> url
  - get_url(rel_path) -> url
  - delete(rel_path) -> None

rel_path — относительный путь внутри хранилища, например
  "cameras/doc_1/artifacts/image_1.png"
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

logger = logging.getLogger(__name__)


class ImageStorage(ABC):
    """Базовый интерфейс хранилища изображений."""

    @abstractmethod
    def save(self, rel_path: str, data: bytes) -> str:
        """
        Сохраняет файл, возвращает нормализованный rel_path (без ведущего /).
        Полный URL собирается отдельно через build_image_url(rel_path, config).
        """

    @abstractmethod
    def get_url(self, rel_path: str) -> str:
        """Полный URL для rel_path (для превью / отладки; не используется в индексации)."""

    @abstractmethod
    def delete(self, rel_path: str) -> None:
        """Удаляет файл (если существует). Ошибки не критичны."""


class LocalImageStorage(ImageStorage):
    """
    Файловое хранилище: файлы кладутся в base_dir, раздаются по url_prefix.

    Пример:
        storage = LocalImageStorage(
            base_dir=Path("static/images"),
            url_prefix="/static/images",
        )
        url = storage.save("cameras/doc_1/img.png", png_bytes)
        # url == "/static/images/cameras/doc_1/img.png"
    """

    def __init__(self, base_dir: Path, url_prefix: str = "/static/images"):
        self.base_dir = Path(base_dir)
        self.url_prefix = url_prefix.rstrip("/")

    def save(self, rel_path: str, data: bytes) -> str:
        """
        Сохраняет файл, возвращает нормализованный rel_path (без ведущего /).
        В Milvus идёт именно он; полный URL собирается при чтении.
        """
        clean = rel_path.lstrip("/")
        full_path = self.base_dir / clean
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(data)
        return clean

    def get_url(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        return f"{self.url_prefix}/{clean}"

    def delete(self, rel_path: str) -> None:
        try:
            (self.base_dir / rel_path.lstrip("/")).unlink(missing_ok=True)
        except Exception as e:
            logger.debug("LocalImageStorage.delete(%s) failed: %s", rel_path, e)


class S3ImageStorage(ImageStorage):
    """
    Заглушка для S3-совместимого хранилища (MinIO, AWS S3, R2).

    Когда понадобится:
      1. pip install aioboto3
      2. Реализуйте save/get_url/delete через S3 клиент (async или sync)
      3. В .env: IMAGE_STORAGE_BACKEND=s3 + S3_* переменные

    Требования, которые нужно учесть:
      - Методы синхронные (document_loader синхронный). Внутри можно
        использовать boto3 (sync) или asyncio.run(...) для aioboto3.
      - URL: либо публичный бакет (S3_IMAGES_URL_PREFIX + rel_path),
        либо presigned URL (тогда get_url должен генерировать его).
      - Content-Type желательно выставлять по расширению (image/png, image/jpeg).
    """

    def __init__(
        self,
        bucket: str,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        url_prefix: str = "",
    ):
        self.bucket = bucket
        self.endpoint_url = endpoint_url
        self.access_key = access_key
        self.secret_key = secret_key
        self.url_prefix = url_prefix.rstrip("/")

    def save(self, rel_path: str, data: bytes) -> str:
        raise NotImplementedError(
            "S3ImageStorage.save не реализован. Реализуйте через boto3/aioboto3 "
            "или переключите IMAGE_STORAGE_BACKEND=local."
        )

    def get_url(self, rel_path: str) -> str:
        raise NotImplementedError(
            "S3ImageStorage.get_url не реализован."
        )

    def delete(self, rel_path: str) -> None:
        raise NotImplementedError(
            "S3ImageStorage.delete не реализован."
        )


def create_image_storage(config) -> ImageStorage:
    """
    Фабрика: возвращает ImageStorage согласно config.IMAGE_STORAGE_BACKEND.

    Сейчас поддерживается только "local". "s3" создаёт заглушку —
    при попытке save() она упадёт с NotImplementedError с понятным текстом.
    """
    backend = (getattr(config, "IMAGE_STORAGE_BACKEND", "local") or "local").lower()

    if backend == "local":
        base_dir = Path(config.PROJECT_ROOT) / config.STATIC_IMAGES_DIR
        return LocalImageStorage(
            base_dir=base_dir,
            url_prefix=config.STATIC_IMAGES_URL_PREFIX,
        )

    if backend == "s3":
        logger.warning(
            "IMAGE_STORAGE_BACKEND=s3 — используется заглушка. "
            "save() упадёт с NotImplementedError. Реализуйте S3ImageStorage "
            "или вернитесь на local."
        )
        return S3ImageStorage(
            bucket=config.S3_IMAGES_BUCKET,
            endpoint_url=config.S3_IMAGES_ENDPOINT,
            access_key=config.S3_IMAGES_ACCESS_KEY,
            secret_key=config.S3_IMAGES_SECRET_KEY,
            url_prefix=config.S3_IMAGES_URL_PREFIX,
        )

    raise ValueError(
        f"IMAGE_STORAGE_BACKEND={backend!r} не поддерживается. "
        f"Допустимо: local | s3"
    )