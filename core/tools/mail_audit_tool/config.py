# core/tools/mail_audit_tool/config.py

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


"""Конфигурация mail-audit инструмента."""
import os

SSH_HOST = os.getenv("MAIL_AUDIT_SSH_HOST", "ingrid.center-inform.ru")
SSH_USER = os.getenv("MAIL_AUDIT_SSH_USER", "mail_auditor")
SSH_KEY_PATH = os.getenv(
    "MAIL_AUDIT_SSH_KEY", "config/id_ed25519_mail_auditor"
)

SSH_CONNECT_TIMEOUT = int(os.getenv("MAIL_AUDIT_SSH_CONNECT_TIMEOUT", "10"))
SSH_QUERY_TIMEOUT = int(os.getenv("MAIL_AUDIT_SSH_QUERY_TIMEOUT", "20"))
SSH_KEEPALIVE = int(os.getenv("MAIL_AUDIT_SSH_KEEPALIVE", "30"))
SSH_KEEPALIVE_COUNT_MAX = int(
    os.getenv("MAIL_AUDIT_SSH_KEEPALIVE_COUNT_MAX", "3")
)

RSPAMD_TIMEOUT_S = float(os.getenv("MAIL_AUDIT_RSPAMD_TIMEOUT_S", "6.0"))

# None → относительные даты journalctl; строка → явные границы в этом поясе.
QUERY_TIMEZONE = os.getenv("MAIL_AUDIT_QUERY_TZ", "Europe/Moscow") or None

POSTFIX_IDENTIFIERS = [
    "postfix/qmgr", "postfix/cleanup", "postfix/smtp",
    "postfix/bounce", "postfix/error", "postfix/local",
    "postfix/virtual", "postfix/lmtp", "postfix/pipe",
]

KNOWN_FINAL_STATUSES = {
    "delivered", "bounced", "deferred",
    "rejected_at_connection", "rejected_by_filter",
}

VALID_PERIODS = {"today", "yesterday", "7days", "30days", "all"}

PERIOD_ALIASES = {
    "сегодня": "today",
    "вчера": "yesterday",
    "7дней": "7days",
    "7 дней": "7days",
    "неделя": "7days",
    "месяц": "30days",
    "за месяц": "30days",
    "30 дней": "30days",
    "30дней": "30days",
    "последние 30 дней": "30days",
    "всё": "all",
    "все": "all",
    "all time": "all",
}

# Бюджет messages[] в токенах. vLLM: 12288 total.
# Расклад: schema ~250 + system ~250 + history до 3500 + completion до 2048
#          + buffer. ToolMessage не должен съедать больше ~2000, иначе
#          даже без RAG и истории останется впритык.
#
# ВАЖНО (Variant B): этот бюджет применяется ТОЛЬКО в non-table ветке —
# когда display_messages ≤ MAIL_ATTACH_TABLE_THRESHOLD (обычно 1–5 писем).
# В табличной ветке messages[] в LLM не идут — там бюджет не нужен.
#
# Safety net для «тяжёлого» письма: одно письмо с 200 rspamd-symbols
# может весить 3000+ токенов, и даже при limit=1 бюджет обрежет его.
# «2000 покрывает ~15–20 писем с rspamd» — оценка для случая, когда
# MAIL_ATTACH_TABLE_THRESHOLD поднят до 5 и ветка реально отдаёт 5 писем.
#
# Если итог превышает — режем по количеству писем, а не по символам
# в середине JSON (иначе получим невалидный JSON и модель сломается).
MAX_MESSAGES_TOKENS = 2000

# Максимум уникальных адресов в unique_senders/unique_recipients.
# 15 × ~50 символов = ~750 chars = ~200 токенов — приемлемо.
# Если отправителей больше — модель увидит "unique_senders_total: N"
# и поймёт, что список неполный.
MAX_UNIQUE_ADDRESSES = 15

# Порог: до 5 писем — модель пересказывает сама (коротко, точно),
# больше 5 — таблица через side-channel, модель только summary.
# NB: сейчас дефолт 1 (таблица уже со 2-го письма). Если хотите
# старое поведение «5 и меньше — без таблицы» — поднимите env
# MAIL_ATTACH_TABLE_THRESHOLD до 5.
MAIL_ATTACH_TABLE_THRESHOLD = int(os.getenv("MAIL_ATTACH_TABLE_THRESHOLD", "1"))

# ── Side-channel table ─────────────────────────────
# Сколько строк максимум рендерим в прикреплённой таблице. НЕ влияет
# на LLM-контекст: в табличной ветке messages[] в модель не идёт, поэтому
# здесь можно позволить больше, чем MAX_MESSAGES_TOKENS. Единственное
# ограничение — вменяемый размер Markdown в UI и памяти. 200 — компромисс:
# таблица на 200 строк ~15–25K символов, браузер рендерит мгновенно,
# пользователю обычно нужно «посмотреть глазами», а не скроллить 2000.
#
# limit (параметр tool_call) управляет И таблицей, И messages[] в
# non-table ветке. MAX_TABLE_ROWS — только safety cap сверху (защита
# от limit=1000 в env или от LLM, проигнорировавшего схему).
# Согласован с maximum=200 в схеме tool'а.
MAX_TABLE_ROWS = int(os.getenv("MAIL_MAX_TABLE_ROWS", "200"))

# Потолок journalctl -n N для period='all'. Считается от MAX_TABLE_ROWS
# (MAX_TABLE_ROWS * 10, чтобы был запас на отфильтрованные/нецелевые
# строки в логе), но не больше INITIAL_MAX_LINES_CAP. Защита от 30-сек
# SSH-сканов: даже при MAX_TABLE_ROWS=1000 запросим не больше 2000 строк.
#
# Для явных периодов (today/yesterday/7days/YYYY-MM-DD) лимит НЕ
# применяется — там journalctl отдаёт все матчи за окно, и полный
# parsed уже ограничен самим окном.
INITIAL_MAX_LINES_CAP = int(os.getenv("MAIL_INITIAL_MAX_LINES_CAP", "2000"))

# today / yesterday / 7days / 30days / YYYY-MM-DD — окно ограничено,
# но серверный wrapper journal без -n применяет свой default ~5500
# строк. Явный большой -n обходит этот default.
# 200000 строк ≈ 54000 писем — с запасом на любой реальный объём.
MAIL_INITIAL_MAX_LINES_EXPLICIT = int(os.getenv("MAIL_INITIAL_MAX_LINES_EXPLICIT", "200000"))

# ── Hourly trace bucketing ─────────────────────────
# При period='all' trace-запросы раньше шли одним широким окном на весь
# span initial_lines (20+ дней на проде) — journalctl читал весь лог.
# Группировка qid'ов по часам и запрос только этого часа ± буфер даёт
# 100x+ меньше I/O для типичных запросов (qid'ы кластеризуются в
# последних часах, а не размазаны по всему span).
#
# Буферы компенсируют:
#   - qmgr-строка (где живёт from) может быть на 1-2 мин раньше smtp;
#   - rspamd-лог идёт на несколько секунд раньше qmgr;
#   - deferred-повторы в пределах часа.
MAIL_TRACE_USE_HOURLY_BUCKETS = (
    os.getenv("MAIL_TRACE_USE_HOURLY_BUCKETS", "1") == "1"
)
MAIL_TRACE_HOUR_BUFFER_BEFORE_H = int(
    os.getenv("MAIL_TRACE_HOUR_BUFFER_BEFORE_H", "1")
)
MAIL_TRACE_HOUR_BUFFER_AFTER_H = int(
    os.getenv("MAIL_TRACE_HOUR_BUFFER_AFTER_H", "2")
)

# Merge смежных часовых бакетов: 31 бакет × 4ч = 124ч чтения журнала
# превращается в 18 батчей × ~5ч = 78ч. Если слияние вдруг даст
# деградацию на ваших данных — выключить через env.
MAIL_TRACE_MERGE_HOURLY_GAP_MIN = int(
    os.getenv("MAIL_TRACE_MERGE_HOURLY_GAP_MIN", "60")
)

# Максимальный span одного merged-бакета. Merge сливает смежные часы,
# но останавливается, если итоговое окно превысит N часов.
#
# Зачем: `_query_qids_batched` внутри merged-бакета разбивает qid'ы
# на подбатчи по 12, и каждый подбатч читает ВСЁ окно заново. Merged-
# бакет span=54ч с 43 qid'ами → 4 подбатча × 54ч = 216ч чтения, а не 54ч.
# Ограничение span возвращает «кластеры по 8-12ч», где перекрытие
# подбатчей приемлемо.
#
#   MAIL_TRACE_MERGE_MAX_SPAN_H=8   — консервативно, I/O ~ минимум
#   MAIL_TRACE_MERGE_MAX_SPAN_H=12  — баланс (рекомендуется)
#   MAIL_TRACE_MERGE_MAX_SPAN_H=24  — агрессивно, wall-clock лучше,
#                                      I/O хуже
#   MAIL_TRACE_MERGE_MAX_SPAN_H=0   — без ограничения (текущее поведение)
MAIL_TRACE_MERGE_MAX_SPAN_H = int(
    os.getenv("MAIL_TRACE_MERGE_MAX_SPAN_H", "12")
)