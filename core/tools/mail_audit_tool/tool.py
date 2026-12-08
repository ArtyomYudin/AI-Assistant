# core/tools/mail_audit_tool/tool.py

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


"""Schema + entrypoint check_mail_logs."""
import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from .client import _get_client, AsyncJournalClient
from .config import (
    QUERY_TIMEZONE, RSPAMD_TIMEOUT_S,
    POSTFIX_IDENTIFIERS, KNOWN_FINAL_STATUSES,
    VALID_PERIODS, PERIOD_ALIASES, MAX_MESSAGES_TOKENS, MAX_UNIQUE_ADDRESSES, MAIL_ATTACH_TABLE_THRESHOLD,
    MAX_TABLE_ROWS, INITIAL_MAX_LINES_CAP,
    MAIL_TRACE_USE_HOURLY_BUCKETS,
    MAIL_TRACE_HOUR_BUFFER_BEFORE_H,
    MAIL_TRACE_HOUR_BUFFER_AFTER_H, MAIL_TRACE_MERGE_HOURLY_GAP_MIN, MAIL_TRACE_MERGE_MAX_SPAN_H,
    MAIL_INITIAL_MAX_LINES_EXPLICIT,
)
from .parser import _parse_full_logs, _localize_timestamps
from .patterns import RE_QID
from .periods import _get_time_args, is_valid_period
from ..shared.ad_resolver import resolve_ad_user

# count_tokens — реальная метрика для vLLM (лимит 12288 токенов).
# Байты и символы некоррелированы с токенами: кириллица 2 байта/символ
# в UTF-8, но ~2.5 символа/токен; английский ~4 символа/токен. Поэтому
# бюджет messages[] считаем в токенах, а не в байтах.
from core.common.text import count_tokens
from ..context import attach_table

logger = logging.getLogger(__name__)

MAIL_AUDIT_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "check_mail_logs",
            "description": (
                "Ищет конкретные письма в ИСТОРИИ логов Postfix + Rspamd по "
                "отправителю и/или получателю за период. Для каждого письма "
                "возвращает: timestamp, queue_id, from, to (список получателей), "
                "status (delivered / bounced / deferred / rejected_by_filter / "
                "rejected_at_connection), reason отказа, rspamd-данные (если "
                "запрошены), а также latest_any / latest_delivered / latest_rejected "
                "— для ответа «когда было последнее».\n\n"
                "НЕ используй для: текущего размера очереди на шлюзе (это "
                "check_gateway_status), состояния ящика/УЗ: размер, квота, архив, "
                "права, переадресация, OWA/ActiveSync (это get_exchange_mailbox_info).\n\n"
                "Триггеры: «приходило ли», «когда последнее», «было ли», "
                "«почему заблокировано», «какой spam-score», «кому отправлял», "
                "«что на info@».\n\n"
                "sender/recipient принимают email, домен или ФИО — ФИО резолвится "
                "в email через Active Directory автоматически.\n\n"
                "Примеры маппинга:\n"
                "• «письма ОТ Орлова» → sender='Орлов'\n"
                "• «письма НА Орлова» / «письма Орлову» → recipient='Орлов'\n"
                "• «приходили ли Юдину» → recipient='Юдин'\n"
                "• «что отправлял Иванов» → sender='Иванов'\n"
                "• «письма на info@» → recipient='info@center-inform.ru'"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sender": {
                        "type": "string",
                        "description": (
                            "ОТПРАВИТЕЛЬ (автор письма). "
                            "Маркеры в вопросе: «ОТ кого», «ОТ X», «что отправлял X», "
                            "«кто писал», «X отправлял», «исходящие от X». "
                            "Примеры: «письма от Юдина» → sender='Юдин'. "
                            "«Что отправлял Иванов» → sender='Иванов'. "
                            "Если в вопросе НЕТ предлога «от» и не спрашивается «кто отправлял» — "
                            "скорее всего это recipient, а НЕ sender. "
                            "Принимает email, домен или ФИО. ФИО резолвится в email через AD. "
                            "Оставь пустым, если вопрос только про получателя."
                        ),
                    },
                    "recipient": {
                        "type": "string",
                        "description": (
                            "ПОЛУЧАТЕЛЬ (адресат письма). "
                            "Маркеры в вопросе: «НА X», «НА адрес X», «X получил», "
                            "«приходили ли X», «входящие для X», «письма ДЛЯ X», «К X». "
                            "Примеры: «письма на Орлова» → recipient='Орлов'. "
                            "«Приходили ли письма Юдину?» → recipient='Юдин'. "
                            "«Что на info@?» → recipient='info@center-inform.ru'. "
                            "«На адрес Орлова Николая» → recipient='Орлов Николай'. "
                            "Принимает email, домен или ФИО. ФИО резолвится через AD. "
                            "Оставь пустым, если вопрос только про отправителя."
                        ),
                    },
                    "period": {
                        "type": "string",
                        "pattern": r"^(today|yesterday|7days|30days|all|[0-9]{4}-[0-9]{2}-[0-9]{2})$",
                        "default": "all",
                        "description": (
                            "Период поиска. Выбирай строго по смыслу вопроса:\n"
                            "• 'today' / 'yesterday' / '7days' / '30days' — ТОЛЬКО если пользователь "
                            "явно назвал период: «сегодня», «вчера», «за неделю», «за месяц», "
                            "«за 30 дней».\n"
                            "• 'YYYY-MM-DD' — конкретная дата (например, '2026-11-16'), если в вопросе названо число.\n"
                            "• 'all' — ВСЕГДА, если в вопросе нет явной даты...\n"
                            "  НЕ используй 'today'/'7days' по умолчанию — это главная ошибка. "
                            "Если сомневаешься — выбирай 'all'.\n\n"
                            "СООТВЕТСТВИЕ ФОРМУЛИРОВОК:\n"
                            "• «за месяц» / «за последний месяц» / «за 30 дней» → '30days' "
                            "(НЕ '7days'!)\n"
                            "• «за неделю» / «за 7 дней» → '7days'\n"
                            "• «за квартал» / «за 3 месяца» → 'all' (нет '90days', используй 'all' "
                            "с предупреждением, что может быть медленно)"
                        ),
                    },
                    "count_only": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Если true — возвращает ТОЛЬКО счётчики (total_found, "
                            "delivered_count, rejected_count) и latest_*, без массива messages. "
                            "Используй для вопросов «сколько?», «есть ли?», «было ли?», "
                            "«приходило ли?» — когда нужен факт/количество, а не список писем. "
                            "Для «покажи последние» / «что приходило» оставляй false."
                        ),
                    },
                    "include_rspamd": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Включать ли данные Rspamd (score, symbols) в ответ. "
                            "Устанавливай true ТОЛЬКО если пользователь явно спрашивает про "
                            "спам: «какой spam-score», «какие rules сработали», «почему "
                            "rspamd заблокировал», «какой вес у письма». "
                            "«Заблокировано» / «отклонено» — это про status письма, НЕ про "
                            "rspamd. Для таких вопросов оставляй false. "
                            "Для всех остальных вопросов («приходило ли», «когда последнее», "
                            "«было ли что-то», «доставлено ли») — тоже false."
                        ),
                    },
                    "status_filter": {
                        "type": "string",
                        "enum": ["all", "rejected", "delivered"],
                        "default": "all",
                        "description": (
                            "Фильтр по статусу письма. Работает с count_only=true "
                            "(счётчики только по отфильтрованным) и с count_only=false "
                            "(список только отфильтрованных).\n\n"
                            "КАЖДЫЙ ВОПРОС — НЕЗАВИСИМЫЙ. Если пользователь СМЕНИЛ требование "
                            "(«покажи все» после «покажи заблокированные»), ОБЯЗАТЕЛЬНО "
                            "смени status_filter:\n"
                            "• «покажи все», «все письма», «весь список», «что приходило» "
                            "→ 'all' (не 'rejected'!)\n"
                            "• «заблокированные», «отклонённые», «спам», «отвергнутые» "
                            "→ 'rejected'\n"
                            "• «доставленные», «дошли», «прошли» → 'delivered'\n"
                            "НЕ наследуй значение из предыдущего tool_call — оценивай "
                            "текущий вопрос.\n\n"
                            "• 'rejected' — включает rejected_by_filter + rejected_at_connection.\n"
                            "• 'delivered' — только доставленные.\n"
                            "• 'all' — по умолчанию, если пользователь просит «все» или "
                            "статус не важен."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "default": 15,
                        "minimum": 1,
                        "maximum": 200,
                        "description": (
                            "Сколько писем показать пользователю. Управляет "
                            "и таблицей (side-channel), и messages[] в "
                            "LLM-контексте.\n\n"
                            "КАЖДЫЙ ВОПРОС — НЕЗАВИСИМЫЙ. Если пользователь СМЕНИЛ "
                            "требование («покажи все» после «покажи 10»), ОБЯЗАТЕЛЬНО "
                            "смени limit — НЕ наследуй значение из предыдущего "
                            "tool_call.\n\n"
                            "Выбор значения:\n"
                            "• «покажи все», «весь список», «все письма», "
                            "«полностью», «что приходило за…» → 200 (MAX). "
                            "НЕ оставляй 15 по умолчанию — пользователь получит "
                            "15 строк вместо полного списка.\n"
                            "• «покажи 10 последних» / «первые 5» / «последние N» "
                            "→ ровно N (10, 5).\n"
                            "• «покажи последнее письмо» / «детали одного письма» "
                            "→ 1..3.\n"
                            "• «сколько?» / «есть ли?» / «было ли?» — используй "
                            "count_only=true, limit не важен.\n\n"
                            "Система сама обрежет до реального числа найденных и "
                            "покажет плашку «Показаны N из M», если в журнале больше."
                        ),
                    },
                },
                "required": [],
            },
        },
    }
]


def _resolve_mail_filter(value: str | None) -> tuple[str | None, dict | None]:
    """ФИО/логин → email через AD, email/домен — как есть.

    Возвращает (resolved_value, error_dict):
      - email/домен (содержит @ или точку) → (value, None)
      - ФИО/логин + AD нашёл 1 → (email, None)
      - ФИО/логин + AD нашёл 2+ → (None, error с candidates)
      - ФИО/логин + AD не нашёл → (value, None) — не ломаем, пробуем
                                  grep по строке как есть (может быть домен)
    """
    if not value:
        return None, None

    value = value.strip()

    # Явный email — не резолвим (даже если содержит @ в необычном месте)
    if "@" in value:
        return value, None

    # Похоже на домен: "mail.ru", "spam.example.com" — не резолвим,
    # это не ФИО. Простая эвристика: точка + tld в конце.
    if "." in value and not value[0].isupper():
        return value, None

    # Пробуем AD
    try:
        result = resolve_ad_user(value)
    except Exception as e:
        logger.warning("AD resolve failed for %r: %s", value, e)
        return value, None   # не ломаем запрос, идём с исходной строкой

    if "error" in result:
        # Несколько кандидатов — стоп, нужно уточнение
        if result.get("candidates"):
            return None, {
                "error": result["error"],
                "candidates": result["candidates"],
                "hint": (
                    f"Уточните, кто имеется в виду, или укажите email. "
                    f"Например: 'yudin@center-inform.ru'."
                ),
            }
        # Не нашли в AD — не ошибка, возможно это домен или опечатка.
        # Пробуем grep по строке как есть — journalctl -g 'yudin' может
        # случайно найти что-то. Хуже не будет.
        logger.info("AD resolve: %r not found, using as-is for grep", value)
        return value, None

    email = result.get("email")
    if not email:
        return value, None

    logger.info("AD resolve: %r → %r", value, email)
    return email, None


async def _query_qids_batched(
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


def _build_hourly_trace_batches(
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


def _merge_hourly_batches(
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


def _combined_rspamd_window(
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


def _collect_unique_addresses(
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


def _compact_message(m: Optional[dict], symbols_top: int = 5) -> Optional[dict]:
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


def _build_summary(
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


def _human_period(period: str) -> str:
    """Переводит period в человекочитаемую фразу для заголовка таблицы.

    'all' → 'за всё время', 'today' → 'за сегодня',
    '7days' → 'за 7 дней', '2026-11-16' → 'за 16.11.2026'.
    """
    labels = {
        "all": "за всё время",
        "today": "за сегодня",
        "yesterday": "за вчера",
        "7days": "за 7 дней",
    }
    if period in labels:
        return labels[period]
    try:
        dt = datetime.strptime(period, "%Y-%m-%d")
        return f"за {dt.strftime('%d.%m.%Y')}"
    except ValueError:
        return period


def _apply_status_filter(messages: list[dict], status_filter: str) -> list[dict]:
    """Фильтр по статусу. Работает для count_only и для full-flow одинаково.

    Вызывается дважды: (1) после parsed_initial — чтобы trace обогащал
    только нужные письма; (2) после финального parsed — потому что trace
    пересчитывает parsed из объединённых строк и теряет фильтр.
    """
    if not status_filter or status_filter == "all":
        return messages
    if status_filter == "rejected":
        return [m for m in messages if "rejected" in m["status"]]
    return [m for m in messages if m["status"] == status_filter]


# ---------- Tool entrypoint ----------

async def check_mail_logs(
    sender: Optional[str] = None,
    recipient: Optional[str] = None,
    period: str = "all",
    include_rspamd: bool = False,
    count_only: bool = False,
    status_filter: str = "all",
    limit: int = 15,
) -> str:
    """Ищет письма в логах Postfix и Rspamd на удаленном сервере.

    sender/recipient принимают email, домен или ФИО. ФИО резолвится
    в email через Active Directory — LLM может спросить «письма Юдину»
    без знания точного адреса.
    """

    # ── Резолв ФИО → email через AD ──
    sender_resolved, sender_err = _resolve_mail_filter(sender)
    if sender_err:
        return json.dumps(sender_err, ensure_ascii=False)
    recipient_resolved, recipient_err = _resolve_mail_filter(recipient)
    if recipient_err:
        return json.dumps(recipient_err, ensure_ascii=False)

    # Дальше — как раньше, но с resolved-значениями
    sender = sender_resolved
    recipient = recipient_resolved

    # Normalize period
    p = (period or "").strip().lower()
    p = PERIOD_ALIASES.get(p, p)
    # Fallback: пустая строка (модель запуталась и передала '') — не роняем
    # запрос, а идём с period='all'. Это безопасный default, и пользователь
    # получит данные, а не 'invalid period' ошибку.
    if not p:
        logger.info("check_mail_logs: empty period → fallback to 'all'")
        p = "all"
    if not is_valid_period(p):
        return json.dumps({
            "error": (
                f"invalid period: {period!r}. "
                f"Allowed: {sorted(VALID_PERIODS)} or 'YYYY-MM-DD'"
            )
        }, ensure_ascii=False)
    period = p

    # Normalize limit
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        limit = 15
    # max = MAX_TABLE_ROWS — синхронизировано со схемой (maximum: 200).
    # Если LLM/клиент пришлёт больше — обрежем до safety cap.
    limit = max(1, min(MAX_TABLE_ROWS, limit))

    time_args = _get_time_args(period)

    # (?i) — PCRE2-флаг journalctl -g, регистронезависимый поиск.
    # re.escape нужен, чтобы точки/плюсы в email не трактовались как regex.
    search_term = sender or recipient
    safe_grep = f"(?i){re.escape(search_term)}" if search_term else None

    # Итоговый статус запроса к rspamd. Устанавливается в разных ветках ниже
    # и попадает в ответ, чтобы модель знала, есть ли score/symbols и почему.
    #   not_requested     — include_rspamd=False
    #   skipped_no_qids   — include_rspamd=True, но нет qid'ов для трассировки
    #   skipped_count_only — count_only=True, trace не запускался (см. ниже)
    #   included          — данные rspamd получены (могут быть пустыми)
    #   timeout           — rspamd-trace не уложился в RSPAMD_TIMEOUT_S
    #   error             — rspamd-trace упал с другой ошибкой
    rspamd_status = "not_requested"

    try:
        ssh = _get_client()

        # --- ЭТАП 1: быстрый поиск упоминаний в Postfix ---

        # Для period='all' сканируем журнал с конца и берём только
        # последние N строк: --reverse -n N останавливает journald после
        # N матчей.
        #
        # N = MAX_TABLE_ROWS * 10 — считаем от потолка display, а не от
        # limit, чтобы при limit=MAX=200 хватило строк журнала на 200
        # писем (N = 2000). При limit < MAX этот запас избыточен, но
        # безопасен: лишние строки просто отбрасываются при построении
        # display_messages = parsed[:min(limit, MAX_TABLE_ROWS)].
        #
        # Защита от двух крайностей: (а) таблица пустая при
        # MAX_TABLE_ROWS=200 и N=500 (не хватает строк на 200 писем),
        # (б) 30-секундный SSH-скан при MAX_TABLE_ROWS=1000 и N=10000
        # (кап INITIAL_MAX_LINES_CAP=2000).
        #
        # Для явных периодов (today/yesterday/7days/YYYY-MM-DD) лимит
        # не ставится — journalctl отдаёт всё за окно, parsed ограничен
        # самим окном.
        if period == "all":
            # 'all' — период не ограничен, жёсткий cap от таймаута
            initial_max_lines = INITIAL_MAX_LINES_CAP  # 2000
        else:
            initial_max_lines = MAIL_INITIAL_MAX_LINES_EXPLICIT
        initial_lines = await ssh.query(
            units=["postfix@-.service"],
            time_args=time_args,
            grep_pattern=safe_grep,
            max_lines=initial_max_lines,
            identifiers=POSTFIX_IDENTIFIERS,
        )
        if not initial_lines:
            resp = {
                "total_found": 0,
                "delivered_count": 0,
                "rejected_count": 0,
                "returned": 0,
                "truncated": False,
                "scan_truncated": False,
                "period": period,
                "timezone": QUERY_TIMEZONE or "UTC",
                "rspamd_status": rspamd_status,
                "latest_any": None,
                "latest_delivered": None,
                "latest_rejected": None,
                "messages": [],
            }
            if period != "all":
                resp["hint"] = (
                    f"Период '{period}' не дал результатов. Если пользователь "
                    f"не ограничивал поиск явно ('сегодня'/'вчера'/...), "
                    f"повтори вызов с period='all'."
                )
            return json.dumps(resp, ensure_ascii=False)

        # --- ЭТАП 2: подготовка trace-запроса ---
        # Собираем qid'ы, их per-qid timestamps (для hourly bucketing),
        # и глобальные границы (fallback для period != 'all').
        qids: set[str] = set()
        qid_timestamps: dict[str, list[str]] = {}
        oldest_ts: Optional[str] = None
        latest_ts: Optional[str] = None
        for line in initial_lines:
            m = RE_QID.search(line)
            ts = line.split(maxsplit=1)[0] if line else ""
            if m:
                qid = m.group(1)
                qids.add(qid)
                if ts:
                    qid_timestamps.setdefault(qid, []).append(ts)
            if ts:
                if oldest_ts is None or ts < oldest_ts:
                    oldest_ts = ts
                if latest_ts is None or ts > latest_ts:
                    latest_ts = ts

        # Для period='all' окно trace-запроса сужается по реальным границам
        # найденных писем. Без этого rspamd-trace сканировал бы весь журнал
        # (7+ дней на тесте, месяцы на проде) — это и было 8.5 сек.
        trace_time_args = time_args
        if period == "all" and oldest_ts and latest_ts:
            try:
                oldest_dt = datetime.strptime(oldest_ts, "%Y-%m-%dT%H:%M:%S%z")
                latest_dt = datetime.strptime(latest_ts, "%Y-%m-%dT%H:%M:%S%z")
                trace_time_args = [
                    "--since", (oldest_dt - timedelta(hours=1)).astimezone(
                        timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "--until", (latest_dt + timedelta(hours=1)).astimezone(
                        timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                ]
            except ValueError:
                pass  # не распарсили timestamp — оставляем окно как было

        # Парсим первый результат ДО второго запроса: если все статусы
        # уже финальные (delivered/bounced/deferred/...), второй запрос
        # не нужен, и мы экономим 3–4 секунды.
        parsed_initial = _parse_full_logs(
            initial_lines, sender, recipient, known_qids=qids,
        )

        # COUNT_ONLY FAST PATH: пропускаем весь trace-этап.
        # Для вопросов «сколько?», «есть ли?», «было ли?» данные о
        # конкретных письмах не нужны — только счётчики (parsed_initial
        # уже даёт delivered_count / rejected_count по статусам из
        # первого запроса) и latest_* (первый элемент по каждому статусу).
        #
        # Экономия:
        #   - по времени: 3–5с (не запускаем trace по qid'ам)
        #   - по контексту: 12K+ токенов → ~200–500 токенов
        # Раньше именно этот сценарий ронял vLLM с 400 «max context
        # length is 12288 tokens»: 50 писем × 30 rspamd-symbols = 12K+.
        #
        # include_rspamd при count_only игнорируется: score/symbols —
        # per-message данные, они не агрегируются в «сколько». Если
        # пользователю нужен spam-score — модель должна вызвать
        # count_only=false, include_rspamd=true, limit=1..3.

        # Фильтр ДО trace: если пользователь просит «только rejected»,
        # не нужно обогащать delivered-письма. Для rejected/deferred/bounced/
        # delivered все статусы в KNOWN_FINAL_STATUSES — trace вообще не
        # запустится, экономим 3–5 сек.
        parsed_initial = _apply_status_filter(parsed_initial, status_filter)

        if count_only:
            parsed = parsed_initial
            if include_rspamd:
                rspamd_status = "skipped_count_only"
        else:
            # ─── Кого обогащать trace'ом ────────────────────────────────
            # 1) unknown_qids — промежуточный статус, нужно дотянуть статус
            unknown_qids = [
                m["queue_id"]
                for m in parsed_initial
                if m["queue_id"] and m["status"] not in KNOWN_FINAL_STATUSES
            ]

            # 2) no_from_qids — recipient-запросы: grep по to=<> не матчит
            #    qmgr-строки, где живёт from=<>. Обогащаем только те, что
            #    реально попадут в ответ (limit) или в latest_*, а не все 50 —
            #    иначе trace по 50 qid'ам = 6+ секунд.
            visible_qids = {
                m["queue_id"]
                for m in parsed_initial[:limit]
                if m["queue_id"] and not m["from"]
            }
            # latest_any/latest_delivered считаются после финального parsed,
            # поэтому здесь — по parsed_initial (те же поля, тот же порядок).
            # Если нужен from у latest — добавь его qid.
            if parsed_initial:
                la = parsed_initial[0]
                if la["queue_id"] and not la["from"]:
                    visible_qids.add(la["queue_id"])
                ld = next(
                    (m for m in parsed_initial if m["status"] == "delivered"),
                    None,
                )
                if ld and ld["queue_id"] and not ld["from"]:
                    visible_qids.add(ld["queue_id"])
            no_from_qids = list(visible_qids)

            if include_rspamd:
                # Для rspamd обогащаем ещё и топ-N свежих (score может быть
                # нужен и для delivered-писем). parsed_initial уже отсортирован
                # desc.
                #
                # Кап 50 на rspamd — независимо от limit. Trace по 200 qid
                # = 15–20с (17 батчей × ~1.5с), неприемлемо для чата.
                # Если в таблице окажется >50 строк, у писем вне топ-50
                # колонки Score/Символы будут «—» — это ожидаемо, не баг.
                sorted_with_qid = sorted(
                    (m for m in parsed_initial if m["queue_id"]),
                    key=lambda m: m["timestamp"],
                    reverse=True,
                )
                enrich_qids = [m["queue_id"] for m in sorted_with_qid[:50]]
                all_qids = list(dict.fromkeys(
                    unknown_qids + no_from_qids + enrich_qids
                ))
            else:
                all_qids = list(dict.fromkeys(unknown_qids + no_from_qids))

            needs_trace = bool(all_qids)

            if needs_trace and all_qids:
                # HOURLY BUCKETING
                # Для period='all' старый trace шёл одним окном на весь span
                # initial_lines (20+ дней на проде) — journalctl читал весь лог.
                # Группировка qid'ов по часам даёт окна [hour-1h, hour+2h]:
                # типичный запрос = 3-5 корзин × 3ч = ~15ч журнала вместо 480ч.
                #
                # Для period != 'all' time_args уже узкий — bucketing не нужен.
                hourly_batches: list[tuple[list[str], list[str]]] = []

                if (
                    MAIL_TRACE_USE_HOURLY_BUCKETS
                    and period == "all"
                    and qid_timestamps
                ):
                    raw_batches = _build_hourly_trace_batches(
                        qid_timestamps=qid_timestamps,
                        qids=all_qids,
                        buffer_before_h=MAIL_TRACE_HOUR_BUFFER_BEFORE_H,
                        buffer_after_h=MAIL_TRACE_HOUR_BUFFER_AFTER_H,
                    )
                    hourly_batches = _merge_hourly_batches(
                        raw_batches,
                        max_gap_min=MAIL_TRACE_MERGE_HOURLY_GAP_MIN,
                        max_span_h=MAIL_TRACE_MERGE_MAX_SPAN_H,
                    )
                    if hourly_batches:
                        # Реальный объём чтения журнала: для каждого merged-
                        # батча _query_qids_batched разбивает qid'ы на
                        # подбатчи по 12, и КАЖДЫЙ подбатч читает всё окно
                        # целиком. Учитываем множитель ceil(len(qids)/12),
                        # иначе лог врёт (было «72h» при реальных 234h).
                        total_read_h = 0.0
                        for qs, ta in hourly_batches:
                            window_h = (
                                datetime.strptime(ta[3], "%Y-%m-%d %H:%M:%S UTC")
                                - datetime.strptime(ta[1], "%Y-%m-%d %H:%M:%S UTC")
                            ).total_seconds() / 3600.0
                            sub_batches = max(1, (len(qs) + 11) // 12)
                            total_read_h += window_h * sub_batches
                        logger.info(
                            "trace: hourly bucketing %d qids → %d batches "
                            "(merged from %d, total_read=%.0fh, buffers -%dh/+%dh)",
                            len(all_qids), len(hourly_batches), len(raw_batches),
                            total_read_h,
                            MAIL_TRACE_HOUR_BUFFER_BEFORE_H,
                            MAIL_TRACE_HOUR_BUFFER_AFTER_H,
                        )
                        for qs, ta in hourly_batches:
                            logger.debug(
                                "trace bucket: %d qids, window=%s",
                                len(qs), ta,
                            )

                # Fallback: старое поведение (одно окно на все qid'ы).
                if not hourly_batches:
                    hourly_batches = [(all_qids, trace_time_args)]
                    logger.info(
                        "trace: single window for %d qids (period=%s)",
                        len(all_qids), period,
                    )

                # Общий rspamd-запрос на объединённое окно всех батчей
                # (rspamd нельзя фильтровать по qid — overlap не окупается).
                rspamd_time_args = _combined_rspamd_window(
                    hourly_batches, trace_time_args
                )

                if include_rspamd:
                    # Postfix: одна задача на корзину (с фильтром по qid).
                    postfix_tasks = [
                        _query_qids_batched(
                            ssh,
                            units=["postfix@-.service"],
                            time_args=ta,
                            qids=qs,
                            batch_size=12,
                            identifiers=POSTFIX_IDENTIFIERS,
                        )
                        for qs, ta in hourly_batches
                    ]
                    # Rspamd: один запрос на объединённое окно.
                    rspamd_task = asyncio.wait_for(
                        ssh.query(
                            units=["rspamd.service"],
                            time_args=rspamd_time_args,
                            grep_pattern="rspamd_task_write_log",
                        ),
                        timeout=RSPAMD_TIMEOUT_S,
                    )

                    n_postfix = len(postfix_tasks)
                    results = await asyncio.gather(
                        *postfix_tasks, rspamd_task, return_exceptions=True,
                    )

                    trace_lines: list[str] = []
                    for i, r in enumerate(results[:n_postfix]):
                        if isinstance(r, Exception):
                            logger.warning(
                                "postfix trace bucket %d failed: %s", i, r,
                            )
                        else:
                            trace_lines.extend(r)

                    rspamd_result = results[n_postfix]
                    if isinstance(rspamd_result, Exception):
                        if isinstance(
                                rspamd_result, (asyncio.TimeoutError, TimeoutError)
                        ):
                            rspamd_status = "timeout"
                        else:
                            rspamd_status = "error"
                        logger.warning(
                            "rspamd trace failed (%s): %s",
                            rspamd_status, rspamd_result,
                        )
                    else:
                        rspamd_status = "included"
                        trace_lines.extend(rspamd_result)
                else:
                    postfix_tasks = [
                        _query_qids_batched(
                            ssh,
                            units=["postfix@-.service"],
                            time_args=ta,
                            qids=qs,
                            batch_size=12,
                            identifiers=POSTFIX_IDENTIFIERS,
                        )
                        for qs, ta in hourly_batches
                    ]
                    results = await asyncio.gather(
                        *postfix_tasks, return_exceptions=True,
                    )
                    trace_lines: list[str] = []
                    for i, r in enumerate(results):
                        if isinstance(r, Exception):
                            logger.warning(
                                "postfix trace bucket %d failed: %s", i, r,
                            )
                            continue
                        trace_lines.extend(r)

                if trace_lines:
                    unique_lines = list(dict.fromkeys(
                        list(initial_lines) + list(trace_lines)
                    ))
                    parsed = _parse_full_logs(
                        unique_lines, sender, recipient, known_qids=qids,
                    )
                else:
                    parsed = parsed_initial

            else:
                # needs_trace=False — все статусы уже известны.
                parsed = parsed_initial
                if include_rspamd and not qids:
                    rspamd_status = "skipped_no_qids"

        parsed = _apply_status_filter(parsed, status_filter)

        # Письма были, но фильтр их всех отсёк — предупреждаем модель.
        if status_filter != "all" and not parsed and initial_lines:
            return json.dumps({
                "total_found": 0,
                "delivered_count": 0,
                "rejected_count": 0,
                "period": period,
                "timezone": QUERY_TIMEZONE or "UTC",
                "status_filter": status_filter,
                "summary": f"Писем со статусом '{status_filter}' не найдено",
                "hint": (
                    f"За период '{period}' письма были, но ни одно не имеет "
                    f"статус '{status_filter}'. Если пользователь хотел увидеть "
                    f"все письма — вызови снова с status_filter='all'."
                ),
                "messages": [],
            }, ensure_ascii=False)

        _localize_timestamps(parsed, QUERY_TIMEZONE)

        delivered_count = sum(1 for m in parsed if m["status"] == "delivered")
        rejected_count = sum(
            1 for m in parsed if "rejected" in m["status"]
        )
        # Поля для ответа на «когда последнее». messages уже отсортированы
        # по timestamp desc — берём первый по нужному критерию.
        latest_any = parsed[0] if parsed else None
        latest_delivered = next(
            (m for m in parsed if m["status"] == "delivered"), None,
        )
        latest_rejected = next(
            (m for m in parsed if "rejected" in m["status"]), None,
        )

        # scan_truncated = True только если journalctl реально упёрся в -n N:
        # вернулось ровно N строк. Если вернулось меньше — это все матчи
        # в журнале, обрезки не было.
        scan_truncated = (
            initial_max_lines is not None
            and len(initial_lines) >= initial_max_lines
        )

        # COUNT_ONLY RETURN: только счётчики + latest_*, без messages[].
        # ~200–500 токенов вместо 12K+ для full flow на busy mailbox
        # (у нас был реальный кейс: 1499 писем × rspamd symbols = 12289
        # токенов, что ровно на 1 токен больше лимита vLLM 12288).
        # latest_* отдаём компактными (top-5 symbols, без null-полей).
        if count_only:
            return json.dumps({
                "summary": _build_summary(
                    total=len(parsed),
                    delivered=delivered_count,
                    rejected=rejected_count,
                ),
                "total_found": len(parsed),
                "delivered_count": delivered_count,
                "rejected_count": rejected_count,
                "period": period,
                "timezone": QUERY_TIMEZONE or "UTC",
                "rspamd_status": rspamd_status,
                "scan_truncated": scan_truncated,
                "latest_any": _compact_message(latest_any),
                "latest_delivered": _compact_message(latest_delivered),
                "latest_rejected": _compact_message(latest_rejected),
                "count_only": True,
                # "note": (
                #     "Передай пользователю счётчики. Если он попросит список — "
                #     "вызови check_mail_logs ещё раз с count_only=false."
                # ),
            }, ensure_ascii=False)

        # ═══════════════════════════════════════════════════════════════
        # DISPLAY-СПИСОК vs LLM-СПИСОК
        # ═══════════════════════════════════════════════════════════════
        # limit — «сколько писем показать пользователю». Управляет обоими
        # списками:
        #
        #   display_messages = parsed[:min(limit, MAX_TABLE_ROWS)]
        #     — рендерится в side-channel-таблицу (если > threshold)
        #     — в non-table ветке идёт как источник для messages[]
        #
        #   MAX_TABLE_ROWS — safety cap сверху. Согласован с maximum
        #     в схеме tool'а (200). Защищает от limit=1000 в env или
        #     от LLM, проигнорировавшего схему.
        #
        #   MAX_MESSAGES_TOKENS — второй cap, только для не-табличной
        #     ветки. Даже при limit=15 одно письмо с 200 rspamd-symbols
        #     может весить 3000+ токенов — тут срабатывает бюджет.
        #
        # Семантика плашки в attach_table:
        #   total_available = len(parsed)  (сколько всего нашли)
        #   rows            = display_messages (сколько показываем)
        #   «Показаны N из M» — честно отображает разницу.
        display_messages: list[dict] = [
            cm for cm in (
                _compact_message(m)
                for m in parsed[:min(limit, MAX_TABLE_ROWS)]
            )
            if cm is not None
        ]

        # ── SIDE-CHANNEL TABLE для больших списков ─────────────────────
        # Порог сравниваем по display_messages, а не по parsed: если
        # MAX_TABLE_ROWS=200, а parsed=500, display=200 — таблица будет,
        # 300 «хвостовых» писем в UI не попадут. Это осознанный компромисс
        # между «показать всё» и «не рендерить 500 строк».
        #
        # Что убираем из payload: messages[] (главный источник ошибок и
        # токенов). Что оставляем: summary + latest_* (для «когда последнее»),
        # unique_senders/recipients (для «от кого / кому»). Модели этого
        # достаточно, чтобы ответить на «сколько / когда / от кого», а
        # детали пользователь видит в прикреплённой таблице.
        if len(display_messages) > MAIL_ATTACH_TABLE_THRESHOLD:
            use_rspamd_cols = include_rspamd and any(
                m.get("rspamd_score") is not None for m in display_messages
            )
            headers = ["Время", "От", "Кому", "Статус", "Причина"]
            if use_rspamd_cols:
                headers += ["Score", "Символы"]

            rows = []
            for m in display_messages:
                row = [
                    m.get("timestamp", ""),
                    m.get("from", "") or "—",
                    ", ".join(m.get("to") or []) or "—",
                    m.get("status", ""),
                    (m.get("reason") or "—")[:100],
                ]
                if use_rspamd_cols:
                    symbols = m.get("rspamd_symbols") or []
                    row.append(str(m.get("rspamd_score", "—")))
                    row.append(", ".join(symbols) if symbols else "—")
                rows.append(row)

            # total_available = len(parsed) — честная плашка «N из M».
            # max_rows = MAX_TABLE_ROWS — на случай, если display_messages
            # вдруг окажется больше лимита (не должно, но защита от
            # изменения MAX_TABLE_ROWS в env между чтениями).
            attach_table(
                title=f"Письма {_human_period(period)}",
                headers=headers,
                rows=rows,
                max_rows=MAX_TABLE_ROWS,
                total_available=len(parsed),
            )

            # unique_* — по display_messages, чтобы совпадало с тем,
            # что видит пользователь в таблице.
            senders_top, senders_total = _collect_unique_addresses(
                display_messages, "from",
            )
            recipients_top, recipients_total = _collect_unique_addresses(
                display_messages, "to",
            )

            logger.info(
                "check_mail_logs: attach_table triggered "
                "(display=%d, parsed=%d, threshold=%d, max_table_rows=%d, "
                "scan_truncated=%s), messages[] removed from LLM payload",
                len(display_messages), len(parsed), MAIL_ATTACH_TABLE_THRESHOLD,
                MAX_TABLE_ROWS, scan_truncated,
            )

            return json.dumps({
                "summary": _build_summary(
                    total=len(parsed),
                    delivered=delivered_count,
                    rejected=rejected_count,
                ),
                "total_found": len(parsed),
                "delivered_count": delivered_count,
                "rejected_count": rejected_count,
                "shown_in_table": len(display_messages),
                "limit_requested": limit,
                # truncated=true ТОЛЬКО когда сработал safety cap:
                # пользователь просил «всё» (limit >= MAX_TABLE_ROWS),
                # но писем больше MAX_TABLE_ROWS. Если limit < len(parsed)
                # по просьбе пользователя — truncated=false (это не обрезка,
                # это исполнение запроса).
                "truncated": (
                    limit >= MAX_TABLE_ROWS and len(parsed) > MAX_TABLE_ROWS
                ),
                "scan_truncated": scan_truncated,
                "period": period,
                "timezone": QUERY_TIMEZONE or "UTC",
                "rspamd_status": rspamd_status,
                "unique_senders": senders_top,
                "unique_senders_total": senders_total,
                "unique_recipients": recipients_top,
                "unique_recipients_total": recipients_total,
                "latest_any": _compact_message(latest_any),
                "latest_delivered": _compact_message(latest_delivered),
                "latest_rejected": _compact_message(latest_rejected),
                "display_mode": "attached_automatically",
                "instruction_for_assistant": (
                    f"Найдено {len(parsed)} писем. Таблица с найденными "
                    "письмами БУДЕТ АВТОМАТИЧЕСКИ ПРИКРЕПЛЕНА системой "
                    "сразу после твоего сообщения. КАТЕГОРИЧЕСКИ "
                    "ЗАПРЕЩЕНО перечислять отдельные письма в тексте — "
                    "сообщи только сводку (сколько доставлено/отклонено, "
                    "от кого последнее) и напиши, что список представлен "
                    "в таблице ниже.\n\n"
                    f"В таблице показано {len(display_messages)} строк "
                    f"из {len(parsed)} найденных (limit_requested="
                    f"{limit}). Если truncated=true — писем в журнале "
                    "больше MAX_TABLE_ROWS, показать все в одном "
                    "сообщении невозможно; предупреди пользователя и "
                    "предложи уточнить period, sender или recipient.\n\n"
                    "Если truncated=false, а показано меньше чем "
                    "total_found — это пользователь сам ограничил число "
                    "писем через limit. НЕ предупреждай, это норма.\n\n"
                    "Если пользователю нужны детали конкретного письма "
                    "или объяснение причины отклонения — уточни у него "
                    "и вызови check_mail_logs повторно с limit=1..3 и "
                    "count_only=false."
                ),
            }, ensure_ascii=False)

        # ═══════════════════════════════════════════════════════════════
        # NON-TABLE ветка: messages[] уходит в LLM
        # ═══════════════════════════════════════════════════════════════
        # display_messages ≤ min(limit, MAX_TABLE_ROWS) и ≤
        # MAIL_ATTACH_TABLE_THRESHOLD (мало, обычно 1–5).
        #
        # limit уже применён при построении display_messages
        # (parsed[:min(limit, MAX_TABLE_ROWS)]), поэтому здесь остаётся
        # только бюджет токенов:
        #   MAX_MESSAGES_TOKENS — safety net от переполнения контекста.
        #                        Одно письмо с 200 rspamd-symbols может
        #                        весить 3000+ токенов.
        #
        # Минимум одно сообщение отдаём всегда, даже если оно превышает
        # бюджет — лучше один большой, чем пустой ответ.
        compact_messages: list[dict] = []
        used_tokens = 0
        for cm in display_messages:
            cm_tokens = count_tokens(json.dumps(cm, ensure_ascii=False))
            if compact_messages and used_tokens + cm_tokens > MAX_MESSAGES_TOKENS:
                break
            compact_messages.append(cm)
            used_tokens += cm_tokens

        # unique_* — по compact_messages, чтобы совпадало с messages[],
        # которые реально видит модель.
        senders_top, senders_total = _collect_unique_addresses(
            compact_messages, "from",
        )
        recipients_top, recipients_total = _collect_unique_addresses(
            compact_messages, "to",
        )

        latest_tokens = sum(
            count_tokens(json.dumps(_compact_message(x), ensure_ascii=False))
            for x in (latest_any, latest_delivered, latest_rejected)
            if x is not None
        )
        logger.debug(
            "check_mail_logs: messages=%d (used_tokens=%d), latest_tokens=%d, "
            "unique_senders=%d/%d, total_payload≈%d tokens",
            len(compact_messages), used_tokens, latest_tokens,
            len(senders_top), senders_total,
            used_tokens + latest_tokens,
        )

        return json.dumps({
            "summary": _build_summary(
                total=len(parsed),
                delivered=delivered_count,
                rejected=rejected_count,
            ),
            "total_found": len(parsed),
            "delivered_count": delivered_count,
            "rejected_count": rejected_count,
            "returned": len(compact_messages),
            # truncated=true ТОЛЬКО если MAX_MESSAGES_TOKENS отрезал
            # часть от того, что юзер/LLM запросил. display_messages
            # уже ≤ limit (parsed[:min(limit, MAX_TABLE_ROWS)]), так
            # что сравнение с compact_messages честно отделяет «бюджет
            # сработал» от «юзер сам попросил меньше, чем нашлось».
            "truncated": len(compact_messages) < len(display_messages),
            # scan_truncated: true означает, что total_found — это
            # «сколько нашли за N матчей», а не «сколько всего в журнале».
            "scan_truncated": scan_truncated,
            "period": period,
            "timezone": QUERY_TIMEZONE or "UTC",
            "rspamd_status": rspamd_status,
            "unique_senders": senders_top,
            "unique_senders_total": senders_total,
            "unique_recipients": recipients_top,
            "unique_recipients_total": recipients_total,
            "latest_any": _compact_message(latest_any),
            "latest_delivered": _compact_message(latest_delivered),
            "latest_rejected": _compact_message(latest_rejected),
            "messages": compact_messages,
        }, ensure_ascii=False)

    except Exception as e:
        logger.exception("check_mail_logs failed")
        return json.dumps({"error": str(e)}, ensure_ascii=False)