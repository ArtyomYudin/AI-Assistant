# core/tools/shared/email_sanitizer.py
"""Санитизация email/домен-аргументов tool-call от типовых багов 8B.

Модель T-lite при генерации tool_call иногда:

  1. Транслитерирует: 'a.pavlov@xcomspb.ru'  → 'a.павлов@xcomspb.ru'
  2. Вставляет пробелы: 's.yudin@xcomspb.ru' → 's. yudin@xcomspb. ru'
  3. Подменяет редкие фамилии на частотные:
     'a.pavlov@xcomspb.ru' → 'a.ivanov@xcomspb.ru'

sanitize_mail_arg ловит все три класса. Основная защита — сверка
с user_query: если в вопросе РОВНО один email, доверяем ему.
"""

import logging
import re

logger = logging.getLogger(__name__)

CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_DOMAIN_RE = re.compile(r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
_ANGLE_EMAIL_RE = re.compile(r"<([^<>]+@[^<>]+)>")
_CYR_RE = re.compile(r"[а-яА-ЯёЁ]")
_LAT_RE = re.compile(r"[a-zA-Z]")
_WS_RE = re.compile(r"\s+")
_BROKEN_EMAIL_RE = re.compile(
    r'([a-zA-Zа-яА-ЯёЁ0-9._%+-](?:\s*[a-zA-Zа-яА-ЯёЁ0-9._%+-]){1,40}\s*@\s*[a-zA-Zа-яА-ЯёЁ0-9.-](?:\s*[a-zA-Zа-яА-ЯёЁ0-9.-]){1,40}\s*\.\s*[a-zA-Zа-яА-ЯёЁ](?:\s*[a-zA-Zа-яА-ЯёЁ]){1,5})'
)


def transliterate_to_latin(text: str) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        if low in CYR_TO_LAT:
            lat = CYR_TO_LAT[low]
            out.append(lat.capitalize() if ch.isupper() else lat)
        else:
            out.append(ch)
    return "".join(out)


def normalize_email_whitespace(value: str) -> str:
    """Чистит пробелы в email; из 'Иванов <iv@corp.ru>' извлекает 'iv@corp.ru'."""
    if not value:
        return value
    if "@" not in value:
        return value.strip()
    angle_match = _ANGLE_EMAIL_RE.search(value)
    if angle_match:
        value = angle_match.group(1)
    return _WS_RE.sub("", value).strip()


def sanitize_mail_arg(
    arg_value: str | None,
    user_query: str = "",
) -> str | None:
    if not arg_value:
        return arg_value

    val = normalize_email_whitespace(arg_value)

    is_email = "@" in val
    is_domain = bool(_DOMAIN_RE.match(val)) or ("." in val and " " not in val and bool(_LAT_RE.search(val)))

    if not (is_email or is_domain):
        return val  # ФИО (включая 'И.И.Иванов') не трогаем

    # ── 1. Сверка с user_query ──
    if user_query and is_email:
        q_emails = {e.lower() for e in _EMAIL_RE.findall(user_query)}
        if len(q_emails) == 1:
            canonical = next(iter(q_emails))
            if canonical != val.lower():
                logger.warning("sanitize_mail_arg: %r -> %r (from user_query)", val, canonical)
                return canonical
        elif len(q_emails) > 1 and "@" in val:
            # Если в вопросе 2 email (отправитель и получатель), матчим по домену
            val_domain = val.split("@")[-1].lower()
            domain_matches = [e for e in q_emails if e.endswith(f"@{val_domain}")]
            if len(domain_matches) == 1 and domain_matches[0] != val.lower():
                logger.warning("sanitize_mail_arg: %r -> %r (by domain match)", val, domain_matches[0])
                return domain_matches[0]

    # ── 2. Fallback: транслитерация кириллицы внутри email/домена ──
    if _CYR_RE.search(val):
        fixed = transliterate_to_latin(val).lower()
        logger.warning("sanitize_mail_arg: %r -> %r (translit fallback)", val, fixed)
        return fixed

    return val.lower()


def sanitize_output_emails(text: str) -> str:
    """Склеивает разорванные пробелами и частично транслитерированные email в ответе LLM."""
    if not text or "@" not in text:
        return text

    def _fix_match(match: re.Match) -> str:
        raw = match.group(0)
        # Если в конце захватилась точка конца предложения (напр. "xcomspb . r u."), отделяем её
        end_dot = "." if raw.endswith(".") else ""
        compact = re.sub(r"\s+", "", raw.rstrip("."))
        if _CYR_RE.search(compact):
            compact = transliterate_to_latin(compact)
        return compact + end_dot

    return _BROKEN_EMAIL_RE.sub(_fix_match, text)
