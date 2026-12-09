"""Компактизация сообщений и сводок для LLM."""
import json
from typing import Optional

from .config import MAX_UNIQUE_ADDRESSES


def collect_unique_addresses(
    messages: list[dict],
    field: str,
    limit: int = MAX_UNIQUE_ADDRESSES,
) -> tuple[list[dict], int]:
    """Собирает уникальные адреса из поля field ('from' или 'to').

    Возвращает (топ-N по частоте, всего уникальных).

    Сортировка: count desc. При равенстве — порядок вставки, а messages
    уже отсортированы desc по timestamp, значит при равной частоте
    самый свежий отправитель будет выше.

    Зачем: на вопрос «от кого эти письма?» без dedup модель получает
    15 писем от одного support@ и отвечает «15 писем от support@...,
    support@..., support@...» — дубли. С unique_senders — одна запись
    с count=15.

    Используется в full-flow ответе. В count_only не нужен — там нет
    messages[] и вопрос «сколько», а не «от кого».
    """
    counts: dict[str, int] = {}
    latest: dict[str, str] = {}
    for m in messages:
        val = m.get(field)
        if not val:
            continue
        # from — строка, to — список; нормализуем к списку
        items = val if isinstance(val, list) else [val]
        for item in items:
            if not item:
                continue
            counts[item] = counts.get(item, 0) + 1
            if item not in latest:
                # первое вхождение = самое свежее (messages sorted desc)
                latest[item] = m["timestamp"]

    total = len(counts)
    sorted_addrs = sorted(counts.keys(), key=lambda k: -counts[k])
    top = [
        {"addr": addr, "count": counts[addr], "last_timestamp": latest[addr]}
        for addr in sorted_addrs[:limit]
    ]
    return top, total


def compact_message(m: Optional[dict], symbols_top: int = 5) -> Optional[dict]:
    """Компактизирует одно сообщение для отправки в LLM.

    - Убирает null/пустые поля (reason, rspamd_score, rspamd_symbols).
    - rspamd_symbols обрезает до top-N по |weight|; полное число — в
      rspamd_symbols_total.
    - reason обрезается до 200 символов.
    - Экономит 60–80% токенов на письмо без потери смысла.
    """
    if m is None:
        return None
    out: dict = {
        "timestamp": m["timestamp"],
        "queue_id": m["queue_id"],
    }
    if m.get("from"):
        out["from"] = m["from"]
    if m.get("to"):
        out["to"] = m["to"]
    out["status"] = m["status"]

    if m.get("reason"):
        reason = m["reason"]
        out["reason"] = reason[:200] + ("…" if len(reason) > 200 else "")

    if m.get("rspamd_score") is not None:
        out["rspamd_score"] = m["rspamd_score"]
    if m.get("rspamd_action"):
        out["rspamd_action"] = m["rspamd_action"]

    syms = m.get("rspamd_symbols") or []
    if syms:
        def _weight(s: str) -> float:
            try:
                return abs(float(s.rsplit("(", 1)[1].rstrip(")")))
            except Exception:
                return 0.0
        top = sorted(syms, key=_weight, reverse=True)[:symbols_top]
        out["rspamd_symbols"] = top
        if len(syms) > symbols_top:
            out["rspamd_symbols_total"] = len(syms)
    return out


def build_summary(
    total: int,
    delivered: int,
    rejected: int,
    # deferred: int = 0,
    # bounced: int = 0,
) -> str:
    """
    Готовая фраза-сводка для LLM. Снижает риск галлюцинации на числовых
    полях: модель не «складывает» total/delivered/rejected в голове,
    а читает готовый текст.
    """
    if total == 0:
        return "Писем не найдено"

    parts = []
    if delivered:
        parts.append(f"{delivered} доставлено")
    if rejected:
        # «отклонено (заблокировано)» — оба термина, чтобы модель
        # не делала mapping "заблокировано → rejected_count" сама.
        parts.append(f"{rejected} отклонено (заблокировано)")
    # if deferred:
    #     parts.append(f"{deferred} отложено")
    # if bounced:
    #     parts.append(f"{bounced} возвращено")

    if not parts:
        return f"Всего {total} писем, статусы не определены"
    if delivered == total:
        return f"Всего {total} писем, все доставлены"
    if rejected == total:
        return f"Всего {total} писем, все отклонены (заблокированы)"
    return f"Всего {total} писем: " + ", ".join(parts)
