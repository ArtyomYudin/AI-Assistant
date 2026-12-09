import json
import logging
import re
from typing import Any

from .client import run_cmdlets

logger = logging.getLogger(__name__)


_BQS_RE = re.compile(r"\((\d[\d,]*)\s+bytes\)")
_SEND_AS_RIGHTS = {"Send-As", "ms-Exch-SMTP-Send-As"}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def as_list(data) -> list:
    """pypsrp отдаёт dict для одного объекта и list для массива."""
    if data is None:
        return []
    if isinstance(data, list):
        return data
    return [data]


def run_or_not_found(steps, *, context: str = ""):
    """run_cmdlets, но 'object not found' → None вместо raise.

    Нужен, чтобы отличать «ящика нет в Exchange» (валидный ответ) от
    «инфраструктура упала» (ошибка). Для specific-user веток возврат None
    превращается в mailbox_missing_response; прочие RuntimeError — raise
    и уходят в общий except в get_exchange_mailbox_info.
    """
    try:
        return run_cmdlets(steps)
    except RuntimeError as e:
        msg = str(e).lower()
        if "couldn't be found" in msg or "не найден" in msg:
            logger.warning("%s: object not found", context)
            return None
        raise


def get_mailbox_or_none(email: str) -> dict | None:
    """Get-Mailbox со всеми полями для size_and_archive → dict | None."""
    mb_raw = run_or_not_found([
        ("Get-Mailbox", {"Identity": email}),
        ("Select-Object", {"Property": [
            "UseDatabaseQuotaDefaults", "ProhibitSendReceiveQuota",
            "ProhibitSendQuota", "Database",
            "ArchiveDatabase", "ArchiveGuid", "ArchiveQuota",
            ]}),
    ], context=f"mailbox {email}")
    return as_list(mb_raw)[0] if mb_raw else None


def mailbox_missing_response(email: str, fio: str, ad_active: bool | None = None) -> str:
    who = f"{fio} ({email})" if fio else email
    return json.dumps({
        "error": f"Ящик {who} не найден в Exchange. "
                 f"Возможно, это группа рассылки, контакт или опечатка в адресе.",
        "fio": fio,
        "email": email,
        "has_mailbox": False,
        "ad_account_active": ad_active,
    }, ensure_ascii=False)


def _format_bytes(b: int) -> str:
    units = ("B", "KB", "MB", "GB", "TB", "PB")
    f = float(b)
    for unit in units:
        if f < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(f)} B"
            if f == int(f):
                return f"{int(f)} {unit}"            # 10 GB
            return f"{f:.2f}".rstrip("0").rstrip(".") + f" {unit}"  # 10.5 GB, 1.23 GB
        f /= 1024
    return f"{b} B"


def _to_bytes(value: Any) -> int | None:
    """ByteQuantifiedSize / 'unlimited' / None → int bytes | None."""
    if value is None:
        return None
    s = str(value).strip()
    if s.lower() in ("unlimited", "неограниченно"):
        return None
    m = _BQS_RE.search(s)
    if m:
        try:
            return int(m.group(1).replace(",", ""))
        except ValueError:
            return None
    return None


def free_space(current: Any, quota: Any, *, unknown_quota: bool = False) -> str:
    """Свободное место. unknown_quota=True → 'н/д' вместо 'без ограничений'
    (когда quota=None означает «не удалось получить», а не «безлимит»)."""
    cur_b = _to_bytes(current)
    if cur_b is None:
        return "н/д"
    if quota is None and not unknown_quota:
        return "без ограничений"
    q_b = _to_bytes(quota)
    if q_b is None:
        return "н/д" if unknown_quota else "без ограничений"
    return _format_bytes(max(0, q_b - cur_b))


def size_bytes_str(value: Any) -> int:
    """Строка размера ('1.2 GB (1234567 bytes)' или '1234567 bytes') → int."""
    return _to_bytes(value) or 0


def has_send_as(extended_rights) -> bool:
    """ExtendedRights может прийти списком ИЛИ строкой 'A, B' от ToString
    MultiValuedProperty. Проверяем оба варианта."""
    if extended_rights is None:
        return False
    if isinstance(extended_rights, (list, tuple)):
        values = {str(r).strip() for r in extended_rights}
    else:
        # MultiValuedProperty → "Send-As, Receive-As" (ToString)
        values = {v.strip() for v in str(extended_rights).split(",")}
    return bool(values & _SEND_AS_RIGHTS)


def looks_like_email(s: str) -> bool:
    """Эвристика для роутинга AD vs Exchange.
    С @ — считаем email/алиасом, без — ФИО/логином."""
    return "@" in s