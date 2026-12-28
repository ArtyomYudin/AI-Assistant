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

from .client import _get_client
from .config import (
    QUERY_TIMEZONE, RSPAMD_TIMEOUT_S,
    POSTFIX_IDENTIFIERS, KNOWN_FINAL_STATUSES,
    VALID_PERIODS, PERIOD_ALIASES, MAX_MESSAGES_TOKENS, MAIL_ATTACH_TABLE_THRESHOLD,
    MAX_TABLE_ROWS, INITIAL_MAX_LINES_CAP,
    MAIL_TRACE_USE_HOURLY_BUCKETS,
    MAIL_TRACE_HOUR_BUFFER_BEFORE_H,
    MAIL_TRACE_HOUR_BUFFER_AFTER_H, MAIL_TRACE_MERGE_HOURLY_GAP_MIN, MAIL_TRACE_MERGE_MAX_SPAN_H,
    MAIL_INITIAL_MAX_LINES_EXPLICIT,
)
from .formatters import build_summary, compact_message, collect_unique_addresses
from .parser import _parse_full_logs, _localize_timestamps, _looks_like_real_qid
from .patterns import RE_QID
from .periods import _get_time_args, is_valid_period, human_period
from .trace import build_hourly_trace_batches, merge_hourly_batches, combined_rspamd_window, query_qids_batched
from ..shared.ad_resolver import resolve_ad_user

# count_tokens — реальная метрика для vLLM (лимит 12288 токенов).
# Байты и символы некоррелированы с токенами: кириллица 2 байта/символ
# в UTF-8, но ~2.5 символа/токен; английский ~4 символа/токен. Поэтому
# бюджет messages[] считаем в токенах, а не в байтах.
from core.common.text import count_tokens
from ..context import attach_table
from ..shared.email_sanitizer import sanitize_mail_arg, _DOMAIN_RE

logger = logging.getLogger(__name__)

# MAIL_AUDIT_TOOL = [
#     {
#         "type": "function",
#         "function": {
#             "name": "check_mail_logs",
#             "description": (
#                 "Ищет конкретные письма в ИСТОРИИ логов Postfix + Rspamd по "
#                 "отправителю и/или получателю за период. Для каждого письма "
#                 "возвращает: timestamp, queue_id, from, to (список получателей), "
#                 "status (delivered / bounced / deferred / rejected_by_filter / "
#                 "rejected_at_connection), reason отказа, rspamd-данные (если "
#                 "запрошены), а также latest_any / latest_delivered / latest_rejected "
#                 "— для ответа «когда было последнее».\n\n"
#                 "НЕ используй для: текущего размера очереди на шлюзе (это "
#                 "check_gateway_status), состояния ящика/УЗ: размер, квота, архив, "
#                 "права, переадресация, OWA/ActiveSync (это get_exchange_mailbox_info).\n\n"
#                 "Триггеры: «приходило ли», «когда последнее», «было ли», "
#                 "«почему заблокировано», «какой spam-score», «кому отправлял», "
#                 "«что на info@».\n\n"
#                 "sender/recipient принимают email, домен или ФИО — ФИО резолвится "
#                 "в email через Active Directory автоматически.\n\n"
#                 "Примеры маппинга:\n"
#                 "• «письма ОТ Орлова» → sender='Орлов'\n"
#                 "• «письма НА Орлова» / «письма Орлову» → recipient='Орлов'\n"
#                 "• «приходили ли Юдину» → recipient='Юдин'\n"
#                 "• «что отправлял Иванов» → sender='Иванов'\n"
#                 "• «письма на info@» → recipient='info@center-inform.ru'"
#             ),
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "sender": {
#                         "description": (
#                             "ОТПРАВИТЕЛЬ (автор письма). "
#                             "Маркеры в вопросе: «ОТ кого», «ОТ X», «что отправлял X», "
#                             "«кто писал», «X отправлял», «исходящие от X».\n\n"
#                             "ФОРМАТ ЗНАЧЕНИЯ (КРИТИЧНО):\n"
#                             "• Email или домен — копируй БУКВА В БУКВУ на ЛАТИНИЦЕ. "
#                             "НИКОГДА не транслитерируй и не переводи email/домен в кириллицу!\n"
#                             "• ФИО — на русском языке (резолвится в email через AD).\n\n"
#                             "Примеры:\n"
#                             "• «письма от Юдина» → sender='Юдин'\n"
#                             "• «Что отправлял Иванов» → sender='Иванов'\n"
#                             "• «письма от a.pavlov@xcomspb.ru» → sender='a.pavlov@xcomspb.ru' "
#                             "(НЕ 'a.павлов@xcomspb.ru'!)\n"
#                             "• «письма с домена xcomspb.ru» → sender='xcomspb.ru'\n\n"
#                             "Если в вопросе НЕТ предлога «от» и не спрашивается «кто отправлял» — "
#                             "скорее всего это recipient, а НЕ sender. "
#                             "Оставь пустым, если вопрос только про получателя."
#                         ),
#                         "anyOf": [
#                             {
#                                 "type": "string",
#                                 "pattern": r"^[a-zA-Z0-9._%+-]*@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
#                             },
#                             {
#                                 "type": "string",
#                                 "pattern": r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
#                             },
#                             {
#                                 "type": "string",
#                                 "pattern": r"^[А-ЯЁа-яё\s.-]+$"
#                             },
#                             {
#                                 "type": "string",
#                                 "pattern": r"^$"
#                             }
#                         ]
#                     },
#                     "recipient": {
#                         "description": (
#                             "ПОЛУЧАТЕЛЬ (адресат письма). "
#                             "Маркеры в вопросе: «НА X», «НА адрес X», «X получил», "
#                             "«приходили ли X», «входящие для X», «письма ДЛЯ X», «К X».\n\n"
#                             "ФОРМАТ ЗНАЧЕНИЯ (КРИТИЧНО):\n"
#                             "• Email или домен — копируй БУКВА В БУКВУ на ЛАТИНИЦЕ. "
#                             "НИКОГДА не транслитерируй и не переводи email/домен в кириллицу!\n"
#                             "• ФИО — на русском языке (резолвится в email через AD).\n\n"
#                             "Примеры:\n"
#                             "• «письма на Орлова» → recipient='Орлов'\n"
#                             "• «Приходили ли письма Юдину?» → recipient='Юдин'\n"
#                             "• «Что на info@?» → recipient='info@center-inform.ru'\n"
#                             "• «письма для a.pavlov@xcomspb.ru» → recipient='a.pavlov@xcomspb.ru' "
#                             "(НЕ 'a.павлов@xcomspb.ru'!)\n"
#                             "• «На адрес Орлова Николая» → recipient='Орлов Николай'\n\n"
#                             "Оставь пустым, если вопрос только про отправителя."
#                         ),
#                         "anyOf": [
#                             {
#                                 "type": "string",
#                                 "pattern": r"^[a-zA-Z0-9._%+-]*@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
#                             },
#                             {
#                                 "type": "string",
#                                 "pattern": r"^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"
#                             },
#                             {
#                                 "type": "string",
#                                 "pattern": r"^[А-ЯЁа-яё\s.-]+$"
#                             },
#                             {
#                                 "type": "string",
#                                 "pattern": r"^$"
#                             }
#                         ]
#                     },
#                     "period": {
#                         "type": "string",
#                         "pattern": r"^(today|yesterday|7days|30days|all|[0-9]{4}-[0-9]{2}-[0-9]{2})$",
#                         "default": "all",
#                         "description": (
#                             "Период поиска. Выбирай строго по смыслу вопроса:\n"
#                             "• 'today' / 'yesterday' / '7days' / '30days' — ТОЛЬКО если пользователь "
#                             "явно назвал период: «сегодня», «вчера», «за неделю», «за месяц», "
#                             "«за 30 дней».\n"
#                             "• 'YYYY-MM-DD' — конкретная дата (например, '2026-11-16'), если в вопросе названо число.\n"
#                             "• 'all' — ВСЕГДА, если в вопросе нет явной даты...\n"
#                             "  НЕ используй 'today'/'7days' по умолчанию — это главная ошибка. "
#                             "Если сомневаешься — выбирай 'all'.\n\n"
#                             "СООТВЕТСТВИЕ ФОРМУЛИРОВОК:\n"
#                             "• «за месяц» / «за последний месяц» / «за 30 дней» → '30days' "
#                             "(НЕ '7days'!)\n"
#                             "• «за неделю» / «за 7 дней» → '7days'\n"
#                             "• «за квартал» / «за 3 месяца» → 'all' (нет '90days', используй 'all' "
#                             "с предупреждением, что может быть медленно)"
#                         ),
#                     },
#                     "count_only": {
#                         "type": "boolean",
#                         "default": False,
#                         "description": (
#                             "Если true — возвращает ТОЛЬКО счётчики (total_found, "
#                             "delivered_count, rejected_count) и latest_*, без массива messages. "
#                             "Используй для вопросов «сколько?», «есть ли?», «было ли?», "
#                             "«приходило ли?» — когда нужен факт/количество, а не список писем. "
#                             "Для «покажи последние» / «что приходило» оставляй false."
#                         ),
#                     },
#                     "include_rspamd": {
#                         "type": "boolean",
#                         "default": False,
#                         "description": (
#                             "Включать ли данные Rspamd (score, symbols) в ответ. "
#                             "Устанавливай true ТОЛЬКО если пользователь явно спрашивает про "
#                             "спам: «какой spam-score», «какие rules сработали», «почему "
#                             "rspamd заблокировал», «какой вес у письма». "
#                             "«Заблокировано» / «отклонено» — это про status письма, НЕ про "
#                             "rspamd. Для таких вопросов оставляй false. "
#                             "Для всех остальных вопросов («приходило ли», «когда последнее», "
#                             "«было ли что-то», «доставлено ли») — тоже false."
#                         ),
#                     },
#                     "status_filter": {
#                         "type": "string",
#                         "enum": ["all", "rejected", "delivered"],
#                         "default": "all",
#                         "description": (
#                             "Фильтр по статусу письма. Работает с count_only=true "
#                             "(счётчики только по отфильтрованным) и с count_only=false "
#                             "(список только отфильтрованных).\n\n"
#                             "КАЖДЫЙ ВОПРОС — НЕЗАВИСИМЫЙ. Если пользователь СМЕНИЛ требование "
#                             "(«покажи все» после «покажи заблокированные»), ОБЯЗАТЕЛЬНО "
#                             "смени status_filter:\n"
#                             "• «покажи все», «все письма», «весь список», «что приходило» "
#                             "→ 'all' (не 'rejected'!)\n"
#                             "• «заблокированные», «отклонённые», «спам», «отвергнутые» "
#                             "→ 'rejected'\n"
#                             "• «доставленные», «дошли», «прошли» → 'delivered'\n"
#                             "НЕ наследуй значение из предыдущего tool_call — оценивай "
#                             "текущий вопрос.\n\n"
#                             "• 'rejected' — включает rejected_by_filter + rejected_at_connection.\n"
#                             "• 'delivered' — только доставленные.\n"
#                             "• 'all' — по умолчанию, если пользователь просит «все» или "
#                             "статус не важен."
#                         ),
#                     },
#                     "limit": {
#                         "type": "integer",
#                         "default": 15,
#                         "minimum": 1,
#                         "maximum": 200,
#                         "description": (
#                             "Сколько писем показать пользователю. Управляет "
#                             "и таблицей (side-channel), и messages[] в "
#                             "LLM-контексте.\n\n"
#                             "КАЖДЫЙ ВОПРОС — НЕЗАВИСИМЫЙ. Если пользователь СМЕНИЛ "
#                             "требование («покажи все» после «покажи 10»), ОБЯЗАТЕЛЬНО "
#                             "смени limit — НЕ наследуй значение из предыдущего "
#                             "tool_call.\n\n"
#                             "Выбор значения:\n"
#                             "• «покажи все», «весь список», «все письма», "
#                             "«полностью», «что приходило за…» → 200 (MAX). "
#                             "НЕ оставляй 15 по умолчанию — пользователь получит "
#                             "15 строк вместо полного списка.\n"
#                             "• «покажи 10 последних» / «первые 5» / «последние N» "
#                             "→ ровно N (10, 5).\n"
#                             "• «покажи последнее письмо» / «детали одного письма» "
#                             "→ 1..3.\n"
#                             "• «сколько?» / «есть ли?» / «было ли?» — используй "
#                             "count_only=true, limit не важен.\n\n"
#                             "Система сама обрежет до реального числа найденных и "
#                             "покажет плашку «Показаны N из M», если в журнале больше."
#                         ),
#                     },
#                 },
#                 "required": [],
#             },
#         },
#     }
# ]


MAIL_AUDIT_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "check_mail_logs",
            "description": (
                "Поиск писем в логах Postfix + Rspamd за период. Возвращает: timestamp, queue_id, "
                "from, to, status (delivered/bounced/deferred/rejected_by_filter/rejected_at_connection), "
                "reason, rspamd (если запрошено), latest_any/delivered/rejected.\n"
                "НЕ для: текущей очереди (check_gateway_status), настроек/квоты/архива ящика (get_exchange_mailbox_info).\n"
                "Правила:\n"
                "1. Укажи хотя бы sender или recipient (если оба неизвестны — уточни у пользователя).\n"
                "2. Email/домен — СТРОГО латиницей буква в букву («от a.ivanov@example.com» -> sender='a.ivanov@example.com').\n"
                "3. ФИО — кириллицей в именительном падеже, ПОЛНОСТЬЮ, как указал пользователь (НЕ отбрасывай имя или отчество!): "
                "«от Иванова Николая» -> sender='Иванов Николай', «Сидоров А.В.» -> recipient='Сидоров А.В.', «от Петрова» -> sender='Петров'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sender": {
                        "type": "string",
                        "description": (
                            "ОТПРАВИТЕЛЬ («от кого», «кто писал», «исходящие от X»). "
                            "Email/домен — латиница ('a.ivanov@example.com'), "
                            "ФИО — кириллица полностью, если указано имя ('Иванов Иван', 'Петров')."
                        ),
                    },
                    "recipient": {
                        "type": "string",
                        "description": (
                            "ПОЛУЧАТЕЛЬ («кому», «на X», «для X», «приходили ли X», «входящие»). "
                            "Email/домен — латиница ('support@example.org'), "
                            "ФИО — кириллица полностью, если указано имя ('Смирнов Николай', 'Кузнецов')."
                        ),
                    },
                    "period": {
                        "type": "string",
                        "pattern": r"^(today|yesterday|7days|30days|all|[0-9]{4}-[0-9]{2}-[0-9]{2})$",
                        "default": "all",
                        "description": (
                            "Временной интервал: 'today' (сегодня), 'yesterday' (вчера), '7days' (неделя/7 дней), "
                            "'30days' (месяц/30 дней), 'YYYY-MM-DD' (точная дата), "
                            "'all' (за весь доступный период хранения логов — до 45 дней; использовать по умолчанию, если срок не указан)."
                        ),
                    },
                    "count_only": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "true — только счётчики и latest_* (для «приходили ли», «было ли», «есть ли», «сколько»). "
                            "false — список писем (только для «покажи», «список», «что приходило»)."
                        ),
                    },
                    "include_rspamd": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "true ТОЛЬКО для вопросов о спам-весе/правилах rspamd («spam-score», «rules»). "
                            "В остальных случаях — false."
                        ),
                    },
                    "status_filter": {
                        "type": "string",
                        "enum": ["all", "rejected", "delivered"],
                        "default": "all",
                        "description": (
                            "Фильтр статуса (оценивай каждый вопрос заново): "
                            "'all' — по умолчанию (если статус не указан явно); "
                            "'rejected' — только заблокированные/отклонённые/спам; "
                            "'delivered' — только доставленные/дошедшие."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 5,
                        "maximum": 200,
                        "description": (
                            "Лимит писем для таблицы: "
                            "200 — «все/весь список/что приходило»; "
                            "50 — по умолчанию; "
                            "N — «последние N/первые N» (не меньше 5)."
                        ),
                    },
                },
                "required": [],
            },
        },
    }
]



def _resolve_mail_filter(
    value: str | None,
    user_query: str = "",
) -> tuple[str | None, dict | None]:
    """ФИО/логин → email через AD, email/домен — как есть.

    user_query — исходный вопрос; нужен для сверки «какой email был
    в вопросе» (модель иногда подменяет pavlov → ivanov или транслит).
    Если user_query пуст — работает только транслит/чистка пробелов.
    """
    if not value:
        return None, None

    # Санитизация: пробелы, транслит, подмена (сверка с user_query)
    cleaned = sanitize_mail_arg(value, user_query=user_query)
    value = cleaned if cleaned else value

    # Явный email — не резолвим
    if "@" in value:
        return value, None

    # Похоже на домен: "mail.ru", "spam.example.com"
    if _DOMAIN_RE.match(value):
        return value, None

    # Пробуем AD (ФИО/логин)
    try:
        result = resolve_ad_user(value)
    except Exception as e:
        logger.warning("AD resolve failed for %r: %s", value, e)
        return value, None

    if "error" in result:
        if result.get("candidates"):
            return None, {
                "error": result["error"],
                "candidates": result["candidates"],
                "hint": (
                    f"Уточните, кто имеется в виду, или укажите email. "
                    f"Например: 'yudin@center-inform.ru'."
                ),
            }
        logger.info("AD resolve: %r not found, using as-is for grep", value)
        return value, None

    email = result.get("email")
    if not email:
        return value, None

    logger.info("AD resolve: %r → %r", value, email)
    return email, None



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
    limit: int = 50, # Синхронизировано со схемой
    user_query: str = "",  # передан из _tool_flow, не из схемы
) -> str:
    """Ищет письма в логах Postfix и Rspamd на удаленном сервере.

    sender/recipient принимают email, домен или ФИО. ФИО резолвится
    в email через Active Directory — LLM может спросить «письма Юдину»
    без знания точного адреса.
    """

    # ── Резолв ФИО → email через AD (с санитизацией email-багов 8B) ──
    sender_resolved, sender_err = _resolve_mail_filter(
        sender, user_query=user_query,
    )
    if sender_err:
        return json.dumps(sender_err, ensure_ascii=False)
    recipient_resolved, recipient_err = _resolve_mail_filter(
        recipient, user_query=user_query,
    )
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
        # if period == "all":
        #     # 'all' — период не ограничен, жёсткий cap от таймаута
        #     initial_max_lines = INITIAL_MAX_LINES_CAP  # 2000
        # else:
        #     initial_max_lines = MAIL_INITIAL_MAX_LINES_EXPLICIT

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
                if _looks_like_real_qid(qid):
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
        # parsed_initial = _apply_status_filter(parsed_initial, status_filter)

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
                    raw_batches = build_hourly_trace_batches(
                        qid_timestamps=qid_timestamps,
                        qids=all_qids,
                        buffer_before_h=MAIL_TRACE_HOUR_BUFFER_BEFORE_H,
                        buffer_after_h=MAIL_TRACE_HOUR_BUFFER_AFTER_H,
                    )
                    hourly_batches = merge_hourly_batches(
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
                rspamd_time_args = combined_rspamd_window(
                    hourly_batches, trace_time_args
                )

                if include_rspamd:
                    # Postfix: одна задача на корзину (с фильтром по qid).
                    postfix_tasks = [
                        query_qids_batched(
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
                        query_qids_batched(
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
                "summary": build_summary(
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
                "latest_any": compact_message(latest_any),
                "latest_delivered": compact_message(latest_delivered),
                "latest_rejected": compact_message(latest_rejected),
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
                compact_message(m)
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
                title=f"Письма {human_period(period)}",
                headers=headers,
                rows=rows,
                max_rows=MAX_TABLE_ROWS,
                total_available=len(parsed),
            )

            # unique_* — по display_messages, чтобы совпадало с тем,
            # что видит пользователь в таблице.
            senders_top, senders_total = collect_unique_addresses(
                display_messages, "from",
            )
            recipients_top, recipients_total = collect_unique_addresses(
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
                "summary": build_summary(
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
                "latest_any": compact_message(latest_any),
                "latest_delivered": compact_message(latest_delivered),
                "latest_rejected": compact_message(latest_rejected),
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
        senders_top, senders_total = collect_unique_addresses(
            compact_messages, "from",
        )
        recipients_top, recipients_total = collect_unique_addresses(
            compact_messages, "to",
        )

        latest_tokens = sum(
            count_tokens(json.dumps(compact_message(x), ensure_ascii=False))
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
            "summary": build_summary(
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
            "latest_any": compact_message(latest_any),
            "latest_delivered": compact_message(latest_delivered),
            "latest_rejected": compact_message(latest_rejected),
            "messages": compact_messages,
        }, ensure_ascii=False)

    except Exception as e:
        logger.exception("check_mail_logs failed")
        return json.dumps({"error": str(e)}, ensure_ascii=False)