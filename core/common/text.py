# core/common/text.py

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
import logging
import os
import re
import time as _time
import json
import tiktoken
from typing import Optional, List
from langchain_core.messages import BaseMessage

import config.rag_config
from core.common.settings import get_config

logger = logging.getLogger(__name__)

# ── Токенизатор: кэш (родной HF + tiktoken fallback) ─────────────

_native_tokenizer = None
_native_tokenizer_failed = False
_fallback_tokenizer = None

_last_attempt = 0.0
RETRY_INTERVAL = 86400.0


# ── Токенизатор эмбеддинга (FRIDA-V2) ───────────────────────────

_embed_tokenizer = None
_embed_tokenizer_failed = False
_embed_last_attempt = 0.0
EMBED_RETRY_INTERVAL = 86400.0


_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _resolve_model_path() -> Optional[str]:
    """
    Определяет путь к папке модели по приоритету:
    1. env LLM_MODEL_PATH (проброшено из docker-compose)
    2. config.RAGConfig.LLM_MODEL_PATH (если поле добавлено)
    3. None — тогда используется fallback
    """
    path = os.getenv("LLM_MODEL_TOKENIZER_PATH")
    if path:
        return path

    try:
        return get_config().LLM_MODEL_TOKENIZER_PATH
    except Exception:
        return None


def _resolve_embed_model_path() -> Optional[str]:
    """
    Путь к папке модели FRIDA-V2 для токенизатора.
    Приоритет:
      1. env EMBEDDING_MODEL_PATH (проброшено из docker-compose)
      2. config.RAGConfig.EMBEDDING_MODEL_PATH (если поле добавлено)
      3. None — fallback на tiktoken
    """
    path = os.getenv("EMBEDDING_MODEL_PATH")
    if path:
        return path

    try:
        return get_config().EMBEDDING_MODEL_PATH
    except Exception:
        return None


def _load_native_tokenizer():
    """
    Ленивая загрузка родного токенизатора модели из LLM_MODEL_PATH.
    При первой ошибке выставляет флаг _native_tokenizer_failed,
    чтобы не пытаться снова на каждый вызов.
    """
    global _native_tokenizer, _native_tokenizer_failed, _last_attempt

    if _native_tokenizer is not None:
        return _native_tokenizer

    now = _time.monotonic()
    if _native_tokenizer_failed and (now - _last_attempt) < RETRY_INTERVAL:
        return None
    _last_attempt = now

    path = _resolve_model_path()
    if not path:
        logger.warning(
            "LLM_MODEL_PATH не задан — используется tiktoken fallback. "
            "Задайте LLM_MODEL_PATH в docker-compose для точного подсчёта токенов."
        )
        _native_tokenizer_failed = True
        return None

    try:
        from transformers import AutoTokenizer
        _native_tokenizer = AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
        )
        _native_tokenizer_failed = False
        logger.info("Родной токенизатор загружен: %s", path)
        return _native_tokenizer
    except Exception as e:
        logger.warning(
            "Не удалось загрузить родной токенизатор из %s (%s). "
            "Использую tiktoken с калибровкой под русский.",
            path, e,
        )
        _native_tokenizer_failed = True
        return None


def _load_embed_tokenizer():
    """
    Ленивая загрузка токенизатора FRIDA-V2.
    При первой ошибке — флаг _embed_tokenizer_failed, чтобы не пытаться
    снова на каждый вызов (аналогично _load_native_tokenizer для LLM).
    """
    global _embed_tokenizer, _embed_tokenizer_failed, _embed_last_attempt

    if _embed_tokenizer is not None:
        return _embed_tokenizer

    now = _time.monotonic()
    if _embed_tokenizer_failed and (now - _embed_last_attempt) < EMBED_RETRY_INTERVAL:
        return None
    _embed_last_attempt = now

    path = _resolve_embed_model_path()
    if not path:
        logger.warning(
            "EMBEDDING_MODEL_PATH не задан — используется tiktoken fallback для "
            "подсчёта токенов эмбеддинга. Задайте EMBEDDING_MODEL_PATH в "
            "docker-compose для точного подсчёта (FRIDA-V2 токенизатор)."
        )
        _embed_tokenizer_failed = True
        return None

    try:
        from transformers import AutoTokenizer
        _embed_tokenizer = AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
        )
        _embed_tokenizer_failed = False
        logger.info("Токенизатор эмбеддинга (FRIDA-V2) загружен: %s", path)
        return _embed_tokenizer
    except Exception as e:
        logger.warning(
            "Не удалось загрузить токенизатор эмбеддинга из %s (%s). "
            "Использую tiktoken с калибровкой под русский.",
            path, e,
        )
        _embed_tokenizer_failed = True
        return None


def _get_fallback_tokenizer():
    global _fallback_tokenizer
    if _fallback_tokenizer is None:
        _fallback_tokenizer = tiktoken.get_encoding("cl100k_base")
    return _fallback_tokenizer


def get_tokenizer():
    """Родной токенизатор модели, если доступен, иначе tiktoken cl100k_base."""
    native = _load_native_tokenizer()
    return native if native is not None else _get_fallback_tokenizer()


def get_embed_tokenizer():
    """Токенизатор FRIDA-V2, если доступен, иначе tiktoken cl100k_base."""
    native = _load_embed_tokenizer()
    return native if native is not None else _get_fallback_tokenizer()


def _encode(tokenizer, text: str):
    """Универсальная обёртка encode: HF и tiktoken принимают разные kwargs."""
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def _decode(tokenizer, ids):
    """Универсальная обёртка decode."""
    try:
        return tokenizer.decode(ids, skip_special_tokens=True)
    except TypeError:
        return tokenizer.decode(ids)


def count_tokens(text: Optional[str], tokenizer=None) -> int:
    """
    Считает токены через родной токенизатор модели.
    Если он недоступен — fallback на tiktoken с калибровкой:
    cl100k завышает русский ~1.33x, поэтому умножаем на 0.75.
    """
    if tokenizer is None:
        tokenizer = get_tokenizer()

    if not text:
        return 0

    if tokenizer is _native_tokenizer and _native_tokenizer is not None:
        return len(_encode(tokenizer, text))

    return int(len(_encode(tokenizer, text)) * 0.75)


def count_embed_tokens(text: Optional[str], tokenizer=None) -> int:
    """
    Считает токены для эмбеддинга (FRIDA-V2).
    Fallback — tiktoken с калибровкой под русский (как у count_tokens).
    """
    if tokenizer is None:
        tokenizer = get_embed_tokenizer()

    if not text:
        return 0

    if tokenizer is _embed_tokenizer and _embed_tokenizer is not None:
        return len(_encode(tokenizer, text))

    return int(len(_encode(tokenizer, text)) * 0.75)


def truncate_text_by_tokens(text: str, max_tokens: int, tokenizer=None) -> str:
    if tokenizer is None:
        tokenizer = get_tokenizer()

    if not text:
        return ""

    tokens = _encode(tokenizer, text)
    if len(tokens) <= max_tokens:
        return text

    return _decode(tokenizer, tokens[:max_tokens])


# ── Хэши ───────────────────────────────────────────────────────

def hash_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# ── Форматирование потокового ответа ───────────────────────────

_EMAIL_RE = re.compile(r"(?<![\w.%+@-])[\w%+-]+(?:\.[\w%+-]+)*@(?:[\w-]+\.)+[a-zA-Z]{2,}", re.ASCII)
_EMAIL_START_RE = re.compile(r"(?<![\w.%+@-])[\w%+-]", re.ASCII)
_EMAIL_GAP_RE = re.compile(r"(?<=[.@-])[ \t]+")


class AnswerEmailFormatter:
    """Убирает вставленные моделью пробелы только в адресах из контекста."""

    def __init__(self, messages: list[BaseMessage]):
        self._addresses = {
            address.lower()
            for message in messages if isinstance(message.content, str)
            for address in _EMAIL_RE.findall(message.content)
        }
        # Адреса из промпта сопоставляем буквально. Не склеиваем «See. Next»
        # и не меняем регистр, пунктуацию или пробелы вокруг адреса.
        patterns = [
            "".join(re.escape(c) + (r"[ \t]*" if c in ".@-" else "") for c in address)
            for address in sorted(self._addresses, key=len, reverse=True)
        ]
        self._pattern = re.compile(
            r"(?<![\w.%+@-])(?:" + "|".join(patterns) + r")(?![\w-])",
            re.ASCII | re.IGNORECASE,
        ) if patterns else None

    def split(self, text: str, *, final: bool = False) -> tuple[str, str]:
        """Готовый текст и хвост, который может продолжиться в следующем токене."""
        if not self._pattern:
            return text, ""

        # Даже полный адрес на границе токена может быть началом более длинного.
        pending = ""
        if not final:
            for match in _EMAIL_START_RE.finditer(text):
                tail = text[match.start():]
                prefix = _EMAIL_GAP_RE.sub("", tail).lower()
                if any(address.startswith(prefix) for address in self._addresses):
                    text, pending = text[:match.start()], tail
                    break
        return self._pattern.sub(lambda m: _EMAIL_GAP_RE.sub("", m.group()), text), pending


# ── Markdown / BM25 ────────────────────────────────────────────

def clean_md_content(content: str) -> str:
    if not content:
        return ""
    content = re.sub(r"<!--.*?-->", "", content, flags=re.DOTALL)
    # НЕ трогаем markdown-картинки — они нужны:
    #   - для _extract_image_refs (сопоставление URL → metadata)
    #   - для LLM (видит, что тут скриншот)
    # Для обычных ссылок [text](url) — negative lookbehind, чтобы не откусить
    # `[alt](url)` часть от `![alt](url)`.
    content = re.sub(r"(?<!!)\[([^\]]+)\]\([^\)]+\)", r"\1", content)
    # УДАЛИТЬ строку: content = re.sub(r"!\[([^\]]*)\]\([^\)]+\)", "", content)
    content = re.sub(r"\n\s*\n", "\n\n", content)
    return content.strip()


def extract_global_bm25_text(md_content: str) -> Optional[str]:
    """Извлекает <!-- bm25: ... --> из всего документа."""
    match = re.search(r"<!--\s*bm25:\s*(.*?)\s*-->", md_content, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else None


def remove_bm25_comments(md_content: str) -> str:
    """Удаляет <!-- bm25: ... --> из текста, чтобы не попал в чанки."""
    return re.sub(r"<!--\s*bm25:.*?-->", "", md_content, flags=re.IGNORECASE | re.DOTALL)


# ── Ранжирование / BM25-запросы ────────────────────────────────

def normalize_score(score: float, ranked_by: str) -> float:
    """
    Нормализует score от Milvus или reranker в диапазон [0, 1].
    """
    try:
        if ranked_by == "reranker":
            return max(0.0, min(1.0, score))
        elif ranked_by == "milvus":
            if 0 <= score <= 1:
                return 1.0 - score
            return min(score / 10.0, 1.0)
    except Exception:
        return 0.0


def remove_stopwords_russian(text: str) -> str:
    """Удаляет стоп-слова из текста для BM25-поиска."""
    if not text:
        return ""
    words = re.findall(r"\b\w+\b", text.lower())
    filtered = [w for w in words if w not in config.rag_config.RUSSIAN_STOPWORDS]
    return " ".join(filtered)


def count_msg_tokens(m: BaseMessage, *, include_role: bool = False) -> int:
    """
    Токены сообщения с учётом tool_calls и tool_call_id.

    include_role=True добавляет примерный overhead на role-маркер chat-template
    ("Human: ", "AI: ", ...). Нужно для консервативных бюджетов — там, где
    число сравнивается с лимитом контекста, а не просто логируется.
    """
    prefix = f"{m.type.capitalize()}: " if include_role else ""
    base = count_tokens(prefix + (m.content or ""))

    tool_calls = getattr(m, "tool_calls", None)
    if tool_calls:
        base += count_tokens(json.dumps(tool_calls, ensure_ascii=False))

    tool_call_id = getattr(m, "tool_call_id", None)
    if tool_call_id:
        base += count_tokens(str(tool_call_id))

    return base


def parse_image_urls(raw) -> List[str]:
    """Парсит поле image_url из Milvus в список URL."""
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(u) for u in raw if u]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(u) for u in parsed if u]
        except json.JSONDecodeError:
            pass
    # Legacy: одиночный URL (не JSON)
    return [s]


def build_image_url(rel_path: str, config) -> str:
    """
    Собирает полный URL из относительного пути (rel_path) и конфига.

    - Если rel_path уже абсолютный (http://, https://, /...) — возвращается как есть
      (обратная совместимость со старыми данными, где в Milvus уже лежали
      URL вида /static/images/...)
    - Если STATIC_IMAGES_BASE_URL задан → {base_url}/{url_prefix}/{rel_path}
    - Иначе → /{url_prefix}/{rel_path} (относительный URL, работает через nginx
      или если STATIC_IMAGES_BASE_URL не нужен)
    """
    if not rel_path:
        return ""
    p = rel_path.strip()
    if p.startswith(("http://", "https://", "/")):
        return p

    base = (getattr(config, "STATIC_IMAGES_BASE_URL", "") or "").rstrip("/")
    prefix = (getattr(config, "STATIC_IMAGES_URL_PREFIX", "/static/images") or "/static/images").strip("/")
    p = p.lstrip("/")

    if base:
        return f"{base}/{prefix}/{p}" if prefix else f"{base}/{p}"
    return f"/{prefix}/{p}" if prefix else f"/{p}"


def replace_image_rel_paths_in_text(text: str, config) -> str:
    """
    В markdown-тексте заменяет относительные пути в `![alt](rel_path)` на полные URL.
    Абсолютные (начинающиеся с http://, https://, /) — не трогает.
    """
    if not text:
        return text

    def _repl(m: re.Match) -> str:
        alt, ref = m.group(1), m.group(2)
        if ref.startswith(("http://", "https://", "/")):
            return m.group(0)  # уже абсолютный — не трогаем
        full = build_image_url(ref, config)
        return f"![{alt}]({full})"

    return _IMG_RE.sub(_repl, text)