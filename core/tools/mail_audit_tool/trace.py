# core/tools/mail_audit_tool/trace.py

import asyncio
import logging

from datetime import datetime, timezone, timedelta
from typing import Optional

from .client import AsyncJournalClient

logger = logging.getLogger(__name__)

async def query_qids_batched(
    ssh: AsyncJournalClient,
    units: list[str],
    time_args: list[str],
    qids: list[str],
    batch_size: int = 12,
    identifiers: Optional[list[str]] = None,
) -> list[str]:
    """Разбивает qid'ы на батчи и выполняет query параллельно.

    PCRE с 50 альтернативами стоит ~6с, с 12 — ~1.5с. 4 батча по 12
    параллельно = max(1.5с) вместо 6с.
    """
    if len(qids) <= batch_size:
        return await ssh.query(
            units=units, time_args=time_args,
            grep_pattern="|".join(qids),
            identifiers=identifiers,
        )
    batches = [
        qids[i:i + batch_size] for i in range(0, len(qids), batch_size)
    ]
    results = await asyncio.gather(
        *[ssh.query(
            units=units, time_args=time_args,
            grep_pattern="|".join(b),
            identifiers=identifiers,
        ) for b in batches],
        return_exceptions=True,
    )
    lines: list[str] = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            logger.warning("trace batch %d failed: %s", i, r)
            continue
        lines.extend(r)
    return lines


def build_hourly_trace_batches(
    qid_timestamps: dict[str, list[str]],
    qids: list[str],
    buffer_before_h: int = 1,
    buffer_after_h: int = 2,
) -> list[tuple[list[str], list[str]]]:
    """Группирует qid'ы по часам их появления и строит узкие окна.

    Для каждого часа, в который попал хотя бы один qid, возвращает
    (qids_в_этом_часе, ["--since", ..., "--until", ...]).

    Окно = [hour_start - buffer_before_h, hour_start + 1h + buffer_after_h].

    Зачем буферы:
      - qmgr-строка (откуда берётся `from`) может быть на минуту раньше
        smtp/delivery-строки для того же qid;
      - rspamd пишет лог чуть раньше qmgr;
      - deferred-повторы могут случиться в том же часе через десятки минут.

    qid, появившийся в нескольких часах (например, deferred с ретраями),
    попадёт в каждую из этих корзин — его строки достанутся из обоих
    окон, дубликаты схлопнет `dict.fromkeys` перед `_parse_full_logs`.

    Возвращает пустой список, если ни у одного qid нет валидного
    timestamp'а — вызывающий код откатится на старое широкое окно.
    """
    hour_to_qids: dict[datetime, set[str]] = {}

    for qid in qids:
        for ts_str in qid_timestamps.get(qid, []):
            try:
                dt = datetime.strptime(ts_str, "%Y-%m-%dT%H:%M:%S%z")
            except ValueError:
                continue
            hour_start = dt.astimezone(timezone.utc).replace(
                minute=0, second=0, microsecond=0,
            )
            hour_to_qids.setdefault(hour_start, set()).add(qid)

    result: list[tuple[list[str], list[str]]] = []
    for hour_start, hour_qids in sorted(hour_to_qids.items()):
        since = (hour_start - timedelta(hours=buffer_before_h)).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        until = (hour_start + timedelta(hours=1 + buffer_after_h)).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        result.append((
            sorted(hour_qids),
            ["--since", since, "--until", until],
        ))
    return result


def merge_hourly_batches(
    batches: list[tuple[list[str], list[str]]],
    max_gap_min: int = 60,
    max_span_h: int = 12,
) -> list[tuple[list[str], list[str]]]:
    """Сливает смежные часовые бакеты в более широкие окна.

    Каждая часовая корзина — окно [hour-1h, hour+2h] = 4 часа. Соседние
    корзины перекрываются на 3 часа → journalctl многократно читает одни
    и те же строки. Merge превращает «N корзин × 4ч» в «1 окно × (N+3)ч».

    Для busy mailbox с 53 qid'ами размазанными по 5 дням это даёт
    31 бакет → 18 батчей, 124ч → 78ч чтения журнала.

    max_gap_min — максимальный зазор между until предыдущего и since
    следующего, при котором ещё сливаем. 60 минут — это «слить часы
    в пределах одного окна разброса». Если бакеты разнесены на >1ч
    (например, письма в 10:00 и 18:00) — не сливаем, иначе одно
    огромное окно прочитает лишние 8ч.
    max_span_h — максимальный span одного merged-окна в часах. Останавливает
    merge, если окно уже широкое: иначе один merged-бакет на 54ч с 43 qid'ами
    внутри `_query_qids_batched` разбивается на 4 подбатча, каждый из которых
    читает все 54ч. 0 = без ограничения (осторожно: I/O растёт линейно).
    """
    if not batches:
        return []

    def _parse(s: str) -> datetime:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S UTC").replace(
            tzinfo=timezone.utc
        )

    parsed: list[tuple[list[str], datetime, datetime]] = []
    malformed: list[tuple[list[str], list[str]]] = []

    for qids, ta in batches:
        try:
            since = _parse(ta[1])
            until = _parse(ta[3])
        except (IndexError, ValueError):
            malformed.append((qids, ta))
            continue
        parsed.append((qids, since, until))

    parsed.sort(key=lambda x: x[1])

    merged: list[tuple[list[str], datetime, datetime]] = []
    for qids, since, until in parsed:
        if merged:
            last_qids, last_since, last_until = merged[-1]
            gap_min = (since - last_until).total_seconds() / 60.0
            new_until = max(last_until, until)
            new_span_h = (new_until - last_since).total_seconds() / 3600.0
            # Сливаем только если (а) gap маленький И (б) span не
            # превысит лимит. max_span_h=0 → без ограничения.
            span_ok = (max_span_h <= 0) or (new_span_h <= max_span_h)
            if gap_min <= max_gap_min and span_ok:
                merged[-1] = (
                    sorted(set(last_qids) | set(qids)),
                    last_since,
                    new_until,
                )
                continue
        merged.append((qids, since, until))

    result: list[tuple[list[str], list[str]]] = []
    for qids, since, until in merged:
        result.append((
            qids,
            [
                "--since", since.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "--until", until.strftime("%Y-%m-%d %H:%M:%S UTC"),
            ],
        ))
    result.extend(malformed)
    return result


def combined_rspamd_window(
    batches: list[tuple[list[str], list[str]]],
    fallback: list[str],
) -> list[str]:
    """Склеивает окна всех батчей в один общий для rspamd-запроса.

    rspamd нельзя фильтровать по qid (нет соответствия 1:1), поэтому
    делаем один запрос на объединённое окно вместо N запросов с
    перекрытием. Для contiguous-корзин (12:00, 13:00, 14:00) объединение
    даст [11:00, 17:00] вместо трёх [11:00-15:00] + [12:00-16:00] + [13:00-17:00].
    """
    valid = [ta for _, ta in batches if ta and len(ta) == 4]
    if not valid:
        return fallback
    if len(valid) == 1:
        return valid[0]
    return ["--since", valid[0][1], "--until", valid[-1][3]]
