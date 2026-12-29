# core/tools/arg_validation.py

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
Validation and normalization for tool_call arguments before invocation.

Context: 8B model (tool_check router) sometimes "substitutes" words from
the user's answer (e.g. "личный", "общий", "да") as `user_identifier` or
`sender`/`recipient` when answering a clarification. This module provides
deterministic validation to catch those and reject tool_calls.
"""

import re
from typing import List, Optional

from core.tools.registry import get_subject_arg_keys

# Regexes for "subject" values (email / login / name)
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_LOGIN_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_NAME_RE = re.compile(r"^[А-Яа-яЁё]+(?:[\s\-]+[А-Яа-яЁё]+)+$")
_NAME_WITH_INITIALS_RE = re.compile(
    r"([А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*)\s+([А-Яа-яЁё]\.(?:\s*[А-Яа-яЁё]\.)?)"
)
_SURNAME_SUFFIX_RE = re.compile(
    r"(ов|ев|ёв|ин|ын|ский|цкий|ой|ая|ых|их|ова|ева|ина|ына)$",
    re.IGNORECASE,
)
_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

# Known non-subject words (answers to RAG clarifications, common verbs)
_NOT_SUBJECT_WORDS = {
    "личный", "общий", "первый", "второй", "третий",
    "да", "нет", "оба", "все", "всё", "какой", "какая", "какие",
    "показать", "покажи", "уточнить", "можно", "нужно",
}


def looks_like_subject(value: str) -> bool:
    """True для email / логина / ФИО / одиночной фамилии."""
    if not value or not value.strip():
        return False
    v = value.strip()

    if _EMAIL_RE.search(v):
        return True
    if 2 <= len(v) <= 64 and _LOGIN_RE.match(v):
        return True
    if _NAME_RE.match(v) or _NAME_WITH_INITIALS_RE.fullmatch(v):
        return True
    # Одиночная кириллическая фамилия с типичным суффиксом
    if (v.isalpha()
            and all("А" <= c.upper() <= "Я" or c in "Ёё" for c in v)
            and 3 <= len(v) <= 30
            and _SURNAME_SUFFIX_RE.search(v)
            and v.lower() not in _NOT_SUBJECT_WORDS):
        return True
    return False


def find_invalid_subject(tool_calls: List[dict]) -> Optional[tuple]:
    """
    Возвращает (tool_name, arg_key, value) первого невалидного субъекта,
    или None если все валидны.

    Пустое значение тоже невалидно: tool без субъекта вернёт «не найден»
    → шум в ответе. Router должен был либо уточнить, либо не вызывать tool.
    """
    for tc in tool_calls:
        name = tc.get("name", "")
        keys = get_subject_arg_keys(name)
        if not keys:
            continue
        args = tc.get("args") or {}
        for key in keys:
            val = args.get(key)
            if not val:
                return (name, key, "")
            if not looks_like_subject(str(val)):
                return (name, key, str(val))
    return None


def is_truncated_json(content: str) -> bool:
    """
    True если content похож на обрезанный JSON (router не дописал tool_call).

    Признаки: начинается с `{` или `[`, но не заканчивается на `}` / `]`.
    Используется в _dispatch для более точной диагностики.
    """
    if not content:
        return False
    c = content.strip()
    return c.startswith(("{", "[")) and not c.endswith(("}", "]"))


def normalize_fio(value: str) -> str:
    """
    Title Case для ФИО: 'иванов иван' → 'Иванов Иван'.
    Инициалы приводятся к верхнему регистру: 'иванов и.и.' → 'Иванов И.И.'.

    Не трогает:
      - значения без кириллицы (email, логины)
      - другие значения с точкой
    """
    if not value:
        return value
    if not _CYRILLIC_RE.search(value):
        return value
    v = " ".join(value.strip().split())
    abbreviated_name = _NAME_WITH_INITIALS_RE.fullmatch(v)
    if abbreviated_name:
        surname, initials = abbreviated_name.groups()
        return f"{surname.title()} {initials.upper()}"
    if "." in v:
        return v
    return " ".join(w.capitalize() if w else w for w in v.split())
