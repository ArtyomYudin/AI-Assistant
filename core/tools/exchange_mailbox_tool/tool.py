# core/tools/exchange_mailbox_tool/tool.py
import json
import logging
import re
from typing import Any

from core.tools.context import attach_table

from .config import INLINE_THRESHOLD, MAX_TABLE_ROWS, EXCHANGE_HOST
from .client import run_cmdlets
from ..shared.ad_resolver import resolve_ad_user, list_ad_users
from .helpers import (
    as_list, mailbox_missing_response, run_or_not_found,
    size_bytes_str, get_mailbox_or_none, free_space, has_send_as,
    looks_like_email, EMAIL_RE,
)

logger = logging.getLogger(__name__)


# EXCHANGE_MAILBOX_TOOL = [
#     {
#         "type": "function",
#         "function": {
#             "name": "get_exchange_mailbox_info",
#             "description": (
#                 "Данные о почтовых ящиках Exchange 2019 и УЗ в AD: статус, пароль, "
#                 "размер и квота, архив, права (FullAccess/Send-As), переадресация, "
#                 "OWA/ActiveSync/MAPI, время последнего входа. "
#                 "НЕ используй для: поиска конкретных писем в истории (это "
#                 "check_mail_logs), текущего размера очереди на шлюзе и статуса "
#                 "служб шлюза (это check_gateway_status), tracking-логов, "
#                 "групп рассылки."
#             ),
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "user_identifier": {
#                         "type": "string",
#                         "description": (
#                             "Email (ivanov@center-inform.ru), логин (ivanov) или ФИО ('Иванов Иван'). "
#                             "Примеры: 'ivanov@center-inform.ru', 'ivanov', 'Иванов Иван', 'ALL'. "
#                             "Если вопрос про ВСЕХ пользователей ('у кого переадресация', "
#                             "'у кого нет OWA') — строго 'ALL'. "
#                             "НЕ используй этот инструмент для очереди на шлюзе — для неё отдельный инструмент."
#                         ),
#                     },
#                     "query_type": {
#                         "type": "string",
#                         "enum": [
#                             "status_and_password",
#                             "size_and_archive",
#                             "permissions",
#                             "forwarding",
#                             "client_access",
#                             "last_logon",
#                         ],
#                         "description": (
#                             "Категория данных. Значения:\n"
#                             "- status_and_password — статус УЗ, email/логин/ФИО, дата смены пароля. "
#                             "Поля: fio, login, email, is_active, is_locked, password_last_set. "
#                             "Триггеры: статус, активна, заблокирована, пароль. ALL: да.\n"
#                             "- size_and_archive — размер ящика, квота, свободное место; архив: включён/размер/свободно. "
#                             "Поля: email, current_size, quota_limit, free_space, archive_enabled, archive_current_size, archive_quota_limit, archive_free_space. "
#                             "Триггеры: размер, квота, место, архив, подключён. ALL: да (без размеров архива).\n"
#                             "- permissions — FullAccess и Send-As. Поля: email, full_access, send_as. "
#                             "Триггеры: права, доступ, full access, send-as. ALL: нет.\n"
#                             "- forwarding — переадресация. Поля: email, forwarding_enabled, forward_to, keep_copy_in_mailbox. "
#                             "Триггеры: переадресация, перенаправление. ALL: да.\n"
#                             "- client_access — OWA / ActiveSync / MAPI / IMAP / POP. "
#                             "Поля: email, active_sync_enabled, owa_enabled, mapi_enabled, "
#                             "imap_enabled, pop_enabled. "
#                             "Триггеры: OWA, ActiveSync, мобильный, MAPI, IMAP, POP, веб-почта. ALL: да.\n"
#                             "- last_logon — время последнего входа (IP недоступен). "
#                             "Поля: email, last_logon_time, last_logged_on_user_account. "
#                             "Триггеры: последний вход, когда заходил. ALL: нет.\n"
#                             "\n"
#                             "Все specific-user ответы содержат поля ad_account_found (есть ли УЗ в AD), "
#                             "ad_account_active, ad_account_locked. Для общих ящиков, алиасов и контактов "
#                             "ad_account_found=false, ad_account_active=null — это нормально: ящик в Exchange "
#                             "есть, но УЗ в AD для него нет. Не сообщай пользователю об ошибке в этом случае."
#                         ),
#                     },
#                 },
#                 "required": ["user_identifier", "query_type"],
#             },
#         },
#     }
# ]

EXCHANGE_MAILBOX_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "get_exchange_mailbox_info",
            "description": (
                "Настройки и состояние ящика Exchange 2019 и УЗ в AD: статус/пароль, "
                "размер/квота/архив, права (FullAccess/Send-As), настройка переадресации, "
                "доступ (OWA/ActiveSync/MAPI/IMAP/POP), последний вход."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_identifier": {
                        "type": "string",
                        "description": (
                            "ФИО, email или логин сотрудника. "
                            "Формат: 'ivanov@center-inform.ru', 'ivanov', 'Иванов Иван'. "
                            "Если пользователь не назвал конкретного субъекта в ТЕКУЩЕМ вопросе "
                            "или в истории диалога — НЕ вызывай инструмент, верни content = \"\"."
                        ),
                    },
                    "query_type": {
                        "type": "string",
                        "enum": [
                            "status_and_password",
                            "size_and_archive",
                            "permissions",
                            "forwarding",
                            "client_access",
                            "last_logon",
                        ],
                        "description": (
                            "Категория:\n"
                            "• status_and_password — статус УЗ, блокировка, смена пароля (ALL: да)\n"
                            "• size_and_archive — размер ящика, квота, свободное место, архив (ALL: да)\n"
                            "• permissions — права FullAccess и Send-As (ALL: нет)\n"
                            "• forwarding — настройка переадресации на ящике: включена ли и куда (ALL: да)\n"
                            "• client_access — OWA, ActiveSync, мобильный, MAPI, IMAP, POP (ALL: да)\n"
                            "• last_logon — время последнего входа (ALL: нет)"
                        ),
                    },
                },
                "required": ["user_identifier", "query_type"],
            },
        },
    }
]

def _attach_and_payload(
    title: str,
    headers: list[str],
    rows: list[list[Any]],
    total: int,
    extra: dict | None = None,
) -> dict:
    """Прикрепляет таблицу (side-channel) и отдаёт модели JSON-сводку.

    - total==0: таблицу НЕ прикрепляем (attach_table сам пропускает пустую),
      возвращаем {status:"empty"} — чтобы модель не сказала «список ниже».
    - total>0: attach_table кладёт таблицу в UI; в JSON-ответ уходит
      instruction_for_assistant с запретом перечислять строки в тексте.
    - truncated=true при total > MAX_TABLE_ROWS: таблица обрезана,
      модель должна предупредить пользователя.
    """
    if total == 0:
        payload = dict(extra or {})
        payload.update({
            "total_found": 0,
            "status": "empty",
            "message": "Записей не найдено.",
            "display_mode": "inline",
        })
        return payload

    shown = min(total, MAX_TABLE_ROWS)
    truncated = total > MAX_TABLE_ROWS

    attach_table(
        title=title,
        headers=headers,
        rows=rows,
        max_rows=MAX_TABLE_ROWS,
        total_available=total,
    )

    payload = dict(extra or {})
    payload.update({
        "total_found": total,
        "shown_in_table": shown,
        "truncated": truncated,
        "display_mode": "attached_automatically",
        "instruction_for_assistant": (
            f"Найдено {total} записей. Таблица БУДЕТ АВТОМАТИЧЕСКИ "
            "ПРИКРЕПЛЕНА системой сразу после твоего сообщения. "
            "КАТЕГОРИЧЕСКИ ЗАПРЕЩЕНО перечислять отдельные строки в тексте — "
            "сообщи только сводку (сколько всего, ключевые категории) и "
            "напиши, что список представлен в таблице ниже.\n\n"
            f"В таблице показано {shown} из {total}. "
            "Если truncated=true — записей больше MAX_TABLE_ROWS, "
            "предупреди пользователя и предложи уточнить фильтр.\n\n"
            "Если нужны детали по конкретному пользователю — попроси "
            "уточнить, кого именно, и вызови инструмент снова с "
            "user_identifier=<email/login/ФИО>."
        ),
    })
    return payload


def _add_ad_warnings(
    data: dict,
    *,
    fio: str,
    email: str,
    ad_found: bool,
    ad_active: bool | None,
    ad_locked: bool | None,
    login: str | None = None,
) -> dict:
    """Добавляет warning-поля в data при проблемах с УЗ в AD.

    Вызывается в каждой specific-user ветке. Деактивированная УЗ —
    частая причина «ящик есть, но письма не читаются». Модель должна
    упомянуть это, даже если вопрос был про размер/права/архив.

    Для shared-ящиков (ad_found=False) — не warning, а note: ящик
    есть, УЗ нет, это норма.
    """
    if not ad_found:
        data["note_ad_missing"] = (
            f"УЗ для {email} не найдена в AD. Это общий ящик, алиас или "
            f"контакт — норма, не ошибка. Ящик в Exchange существует."
        )
        return data

    if ad_active is False:
        who = fio or login or email
        data["warning"] = (
            f"УЗ {who} деактивирована в AD (is_active=false). "
            f"Почтовый ящик существует, но пользователь не может войти. "
            f"ОБЯЗАТЕЛЬНО упомяни это в ответе как предупреждение."
        )
    if ad_locked:
        who = fio or login or email
        data["warning_locked"] = f"УЗ {who} заблокирована (lockout)."
    return data


def get_exchange_mailbox_info(user_identifier: str, query_type: str) -> str:
    """Точка входа для tool-call от модели.

    Роутинг:
      - 'ALL' → mass-отчёт (без изменений)
      - status_and_password → всегда AD (статус УЗ и пароль — только там)
      - email/алиас ('info@…', 'i.ivanov@…') → Exchange-first,
        AD — только для канонизации алиаса в primary и статуса УЗ
      - ФИО/логин ('Тищенко', 'ivanov') → AD-first, при ошибке — стоп
    """
    try:
        is_all = user_identifier.strip().upper() == "ALL"

        # ═══════════════════════════════════════════════════════════
        # MASS-отчёты (ALL)
        # ═══════════════════════════════════════════════════════════
        if is_all:
            if query_type == "forwarding":
                raw = run_or_not_found([
                    ("Get-Mailbox", {"ResultSize": "Unlimited"}),
                    ("Select-Object", {"Property": [
                        "DisplayName", "PrimarySmtpAddress",
                        "ForwardingAddress", "ForwardingSmtpAddress",
                        "DeliverToMailboxAndForward",
                    ]}),
                ], context="forwarding/ALL")
                mailboxes = as_list(raw)

                forwarding = [
                    m for m in mailboxes
                    if m.get("ForwardingAddress") or m.get("ForwardingSmtpAddress")
                ]
                rows = [
                    [
                        m.get("DisplayName", ""),
                        m.get("PrimarySmtpAddress", ""),
                        m.get("ForwardingSmtpAddress") or m.get("ForwardingAddress") or "",
                        "да" if m.get("DeliverToMailboxAndForward") else "нет",
                    ]
                    for m in forwarding
                ]
                payload = _attach_and_payload(
                    title="Ящики с включённой переадресацией",
                    headers=["ФИО", "Email", "Переадресация на", "Копия в ящике"],
                    rows=rows,
                    total=len(rows),
                )
                return json.dumps(payload, ensure_ascii=False)

            elif query_type == "client_access":
                raw = run_or_not_found([
                    ("Get-CASMailbox", {"ResultSize": "Unlimited"}),
                    ("Select-Object", {"Property": [
                        "DisplayName", "PrimarySmtpAddress",
                        "OWAEnabled", "ActiveSyncEnabled", "MAPIEnabled",
                        "ImapEnabled", "PopEnabled",
                    ]}),
                ], context="client_access/ALL")
                items = as_list(raw)
                rows = [
                    [
                        d.get("DisplayName", ""),
                        d.get("PrimarySmtpAddress", ""),
                        "✓" if d.get("OWAEnabled") else "✗",
                        "✓" if d.get("ActiveSyncEnabled") else "✗",
                        "✓" if d.get("MAPIEnabled") else "✗",
                        "✓" if d.get("ImapEnabled") else "✗",
                        "✓" if d.get("PopEnabled") else "✗",
                    ]
                    for d in items
                ]
                total = len(items)
                owa_on = sum(1 for d in items if d.get("OWAEnabled"))
                as_on = sum(1 for d in items if d.get("ActiveSyncEnabled"))
                mapi_on = sum(1 for d in items if d.get("MAPIEnabled"))
                imap_on = sum(1 for d in items if d.get("ImapEnabled"))
                pop_on = sum(1 for d in items if d.get("PopEnabled"))
                payload = _attach_and_payload(
                    title="Доступ клиентов (OWA / ActiveSync / MAPI / IMAP / POP)",
                    headers=["ФИО", "Email", "OWA", "ActiveSync", "MAPI", "IMAP", "POP"],
                    rows=rows,
                    total=total,
                    extra={
                        "summary": {
                            "total": total,
                            "owa": {"enabled": owa_on, "disabled": total - owa_on},
                            "activesync": {"enabled": as_on, "disabled": total - as_on},
                            "mapi": {"enabled": mapi_on, "disabled": total - mapi_on},
                            "imap": {"enabled": imap_on, "disabled": total - imap_on},
                            "pop": {"enabled": pop_on, "disabled": total - pop_on},
                        },
                    },
                )
                return json.dumps(payload, ensure_ascii=False)

            elif query_type == "size_and_archive":
                mb_raw = run_or_not_found([
                    ("Get-Mailbox", {"ResultSize": "Unlimited"}),
                    ("Select-Object", {"Property": [
                        "DisplayName", "PrimarySmtpAddress",
                        "ExchangeGuid", "ArchiveDatabase",
                    ]}),
                ], context="size/ALL")
                mailboxes = as_list(mb_raw)

                stats_by_guid: dict[str, dict] = {}
                size_available = True
                try:
                    st_raw = run_cmdlets([
                        ("Get-MailboxStatistics", {"Server": EXCHANGE_HOST}),
                        ("Select-Object", {"Property": [
                            "DisplayName", "MailboxGuid", "TotalItemSize",
                        ]}),
                    ])
                    for s in as_list(st_raw):
                        guid = str(s.get("MailboxGuid", "")).lower()
                        if guid:
                            stats_by_guid[guid] = s
                except Exception as e:
                    logger.warning("Get-MailboxStatistics -Server failed: %s", e)
                    size_available = False

                rows = []
                for m in mailboxes:
                    guid = str(m.get("ExchangeGuid", "")).lower()
                    stat = stats_by_guid.get(guid, {})
                    size_str = (
                        str(stat.get("TotalItemSize") or "0 B")
                        if size_available else "н/д"
                    )
                    rows.append([
                        m.get("DisplayName", ""),
                        m.get("PrimarySmtpAddress", ""),
                        size_str,
                        "да" if m.get("ArchiveDatabase") else "нет",
                    ])

                rows.sort(key=lambda r: size_bytes_str(r[2]), reverse=True)
                payload = _attach_and_payload(
                    title="Размеры почтовых ящиков (по убыванию)",
                    headers=["ФИО", "Email", "Размер", "Архив"],
                    rows=rows,
                    total=len(rows),
                    extra={
                        "size_available": size_available,
                        "size_unavailable_reason": (
                            None if size_available
                            else "Get-MailboxStatistics -Server не вернул данные "
                                 "(DAG, права, или сервер недоступен). Размеры в таблице — 'н/д'."
                        ),
                    },
                )
                return json.dumps(payload, ensure_ascii=False)

            elif query_type == "status_and_password":
                users = list_ad_users()
                rows = [
                    [
                        u["display_name"],
                        u["login"],
                        u["email"],
                        "активна" if u["is_active"] else "деактивирована",
                        u["pwd_set"],
                    ]
                    for u in users
                ]
                active_count = sum(1 for u in users if u["is_active"])
                payload = _attach_and_payload(
                    title="Учётные записи AD (статус и дата смены пароля)",
                    headers=["ФИО", "Логин", "Email", "Статус УЗ", "Пароль изменён"],
                    rows=rows,
                    total=len(rows),
                    extra={
                        "summary": {
                            "total": len(rows),
                            "active": active_count,
                            "disabled": len(rows) - active_count,
                        },
                    },
                )
                return json.dumps(payload, ensure_ascii=False)

            else:
                return json.dumps({
                    "error": (
                        f"Массовый отчёт 'ALL' для '{query_type}' не поддерживается. "
                        f"Укажите конкретного сотрудника в user_identifier."
                    )
                }, ensure_ascii=False)

        # ═══════════════════════════════════════════════════════════
        # Запросы по конкретному пользователю
        # ═══════════════════════════════════════════════════════════
        # ═══════════════════════════════════════════════════════════
        # status_and_password — ВСЕГДА через AD
        # (is_active, is_locked, password_last_set есть только в AD)
        # ═══════════════════════════════════════════════════════════
        if query_type == "status_and_password":
            ad_user = resolve_ad_user(user_identifier)
            if "error" in ad_user:
                # Для email/shared — подсказка «возможно, это общий ящик»
                if looks_like_email(user_identifier):
                    ad_user["hint"] = (
                        "Возможно, это общий ящик, алиас или контакт без УЗ в AD. "
                        "Статус УЗ и пароль применимы только к пользовательским УЗ."
                    )
                else:
                    ad_user["hint"] = (
                        "Если известен email или логин — укажите их точнее. "
                        "Например: 'ivanov@center-inform.ru' или 'ivanov'."
                    )
            return json.dumps(ad_user, ensure_ascii=False)

        # ═══════════════════════════════════════════════════════════
        # Остальные query_type: определяем email + статус УЗ
        # ═══════════════════════════════════════════════════════════
        ad_user: dict | None = None

        if looks_like_email(user_identifier):
            # ── Email/алиас/shared — Exchange-first ──
            # Get-Mailbox -Identity принимает alias и proxyAddresses,
            # поэтому отдельно резолвить не обязательно. AD — опционально,
            # чтобы: (а) канонизировать алиас в primary, (б) подтянуть статус УЗ.
            email = user_identifier.strip()
            try:
                resolved = resolve_ad_user(email)
                if "error" not in resolved and resolved.get("email"):
                    email = resolved["email"]  # алиас → primary SMTP
                    ad_user = resolved
            except Exception as e:
                # AD — не критичен для email-пути; Exchange сам справится
                logger.warning("AD enrichment failed for %s: %s", email, e)
        else:
            # ── ФИО или логин — только через AD, при ошибке стоп ──
            resolved = resolve_ad_user(user_identifier)
            if "error" in resolved:
                resolved["hint"] = (
                    "Если известен email или логин — укажите их точнее. "
                    "Например: 'ivanov@center-inform.ru' или 'ivanov'."
                )
                return json.dumps(resolved, ensure_ascii=False)
            email = resolved.get("email")
            if not email:
                return json.dumps({
                    "error": f"У пользователя {resolved.get('fio')} в AD "
                             f"не заполнен email (почтовый ящик отсутствует).",
                    "fio": resolved.get("fio"),
                    "has_mailbox": False,
                }, ensure_ascii=False)
            ad_user = resolved

        # Строгая валидация — теперь для обоих путей
        if not EMAIL_RE.match(email):
            return json.dumps({"error": f"Некорректный формат email: {email}"},
                              ensure_ascii=False)

        # Общие поля для всех specific-user веток
        ad_found = ad_user is not None
        ad_active = ad_user.get("is_active") if ad_user else None
        ad_locked = ad_user.get("is_locked") if ad_user else None
        fio = (ad_user.get("fio") if ad_user else "") or ""

        # ── size_and_archive (specific user) ─────────────────────
        if query_type == "size_and_archive":
            mb = get_mailbox_or_none(email)
            if mb is None:
                return mailbox_missing_response(email, fio, ad_active)

            # Квота: если UseDatabaseQuotaDefaults — тянем из базы
            quota = None
            if mb.get("UseDatabaseQuotaDefaults"):
                db_obj = mb.get("Database")
                if db_obj:
                    # Извлекаем строковое имя базы, если пришел словарь/объект
                    if isinstance(db_obj, dict):
                        db_identity = db_obj.get("Name") or db_obj.get("RawIdentity") or str(db_obj)
                    else:
                        db_identity = str(db_obj)

                    try:
                        db_raw = run_cmdlets([
                            ("Get-MailboxDatabase", {"Identity": db_identity}),
                            ("Select-Object", {"Property": ["ProhibitSendReceiveQuota"]}),
                        ])
                        db = as_list(db_raw)[0] if db_raw else {}
                        quota = db.get("ProhibitSendReceiveQuota")
                    except Exception as e:
                        logger.warning("Get-MailboxDatabase failed: %s", e)
            else:
                quota = mb.get("ProhibitSendReceiveQuota")

            # Размер ящика
            try:
                stat_raw = run_cmdlets([
                    ("Get-MailboxStatistics", {"Identity": email}),
                    ("Select-Object", {"Property": ["TotalItemSize"]}),
                ])
                stat = as_list(stat_raw)[0] if stat_raw else {}
            except Exception as e:
                logger.warning("Get-MailboxStatistics failed for %s: %s", email, e)
                stat = {}
            current_size = str(stat.get("TotalItemSize") or "0 B")

            # Архив
            arch_guid = str(mb.get("ArchiveGuid") or "").strip()
            has_valid_guid = bool(arch_guid) and arch_guid not in ("None", "00000000-0000-0000-0000-000000000000")
            arch_enabled = bool(mb.get("ArchiveDatabase")) and has_valid_guid
            arch_quota_raw = mb.get("ArchiveQuota") if arch_enabled else None
            arch_size = None
            arch_error = None

            if arch_enabled:
                try:
                    # Передаём ArchiveGuid вместо -Archive — Exchange гарантированно вернёт статистику архива
                    ast_raw = run_cmdlets([
                        ("Get-MailboxStatistics", {"Identity": arch_guid}),
                        ("Select-Object", {"Property": ["TotalItemSize"]}),
                    ])
                    ast = as_list(ast_raw)[0] if ast_raw else {}
                    arch_size = str(ast.get("TotalItemSize") or "0 B")
                except Exception as e:
                    # В Exchange 2019, если архив включён, но в него ещё ни разу не попадали письма,
                    # Get-MailboxStatistics падает с ошибкой "Mailbox ... doesn't exist" — это штатно (0 B).
                    err_msg = str(e)
                    if "doesn't exist" in err_msg or "не существует" in err_msg.lower():
                        arch_size = "0 B"
                    else:
                        logger.warning("Archive statistics failed for %s (guid=%s): %s", email, arch_guid, e)
                        arch_error = err_msg

            if not mb.get("UseDatabaseQuotaDefaults"):
                quota_source = "mailbox"
            elif quota is not None:
                quota_source = "database"
            else:
                quota_source = "unavailable"

            # Для shared-ящиков fio может быть пустым — попробуем из Exchange
            if not fio:
                fio = str(mb.get("DisplayName") or "")

            data = {
                "email": email,
                "fio": fio,
                "ad_account_found": ad_found,
                "ad_account_active": ad_active,
                "ad_account_locked": ad_locked,
                "current_size": current_size,
                "quota_limit": quota,
                "quota_source": quota_source,
                "free_space": free_space(
                    current_size, quota,
                    unknown_quota=(quota_source == "unavailable"),
                ),
                "archive_enabled": arch_enabled,
                "archive_current_size": arch_size,
                "archive_error": arch_error,
                "archive_quota_limit": arch_quota_raw,
                "archive_free_space": free_space(arch_size, arch_quota_raw) if arch_enabled else None,
            }
            data = _add_ad_warnings(
                data,
                fio=fio, email=email,
                ad_found=ad_found, ad_active=ad_active, ad_locked=ad_locked,
                login=ad_user.get("login") if ad_user else None,
            )
            return json.dumps(data, ensure_ascii=False, default=str)

        # ── permissions (specific user) — inline если ≤ INLINE_THRESHOLD ──
        elif query_type == "permissions":
            perm_raw = run_or_not_found([
                ("Get-MailboxPermission", {"Identity": email}),
                ("Select-Object", {"Property": ["User", "AccessRights", "IsInherited"]}),
            ], context=f"perm {email}")
            if perm_raw is None:
                return mailbox_missing_response(email, fio, ad_active)
            perms = as_list(perm_raw)

            try:
                ad_perm_raw = run_cmdlets([
                    ("Get-ADPermission", {"Identity": email}),
                    ("Select-Object", {"Property": [
                        "User", "ExtendedRights", "IsInherited",
                    ]}),
                ])
                ad_perms = as_list(ad_perm_raw)
            except Exception as e:
                logger.warning("Get-ADPermission failed for %s: %s", email, e)
                ad_perms = []

            full_access = []
            for p in perms:
                if p.get("IsInherited"):
                    continue
                user = str(p.get("User", ""))
                if user.startswith("NT AUTHORITY\\") or user.startswith("S-1-"):
                    continue
                rights = p.get("AccessRights", [])
                rights_str = (
                    ",".join(str(r) for r in rights)
                    if isinstance(rights, list) else str(rights)
                )
                full_access.append({"User": user, "Rights": rights_str})

            send_as = []
            for p in ad_perms:
                if p.get("IsInherited"):
                    continue
                user = str(p.get("User", ""))
                if user.startswith("NT AUTHORITY\\") or user.startswith("S-1-"):
                    continue
                if has_send_as(p.get("ExtendedRights")):
                    send_as.append({"User": user})

            total = len(full_access) + len(send_as)
            if total <= INLINE_THRESHOLD:
                data = {
                    "email": email,
                    "ad_account_found": ad_found,
                    "ad_account_active": ad_active,
                    "ad_account_locked": ad_locked,
                    "full_access": full_access,
                    "send_as": send_as,
                    "total_permissions": total,
                }
                if total == 0:
                    data["note"] = (
                        "Явных делегированных прав нет — только встроенные "
                        "(SELF, SYSTEM, администраторы Exchange). Это нормальный "
                        "ответ, а не ошибка. Сообщи пользователю «явных прав нет»."
                    )
                data = _add_ad_warnings(
                    data,
                    fio=fio, email=email,
                    ad_found=ad_found, ad_active=ad_active, ad_locked=ad_locked,
                    login=ad_user.get("login") if ad_user else None,
                )
                return json.dumps(data, ensure_ascii=False)

            rows = (
                [[p["User"], "FullAccess", p["Rights"]] for p in full_access] +
                [[p["User"], "Send-As", "Send-As"] for p in send_as]
            )
            payload = _attach_and_payload(
                title=f"Права доступа к ящику {email}",
                headers=["Пользователь", "Тип права", "Детали"],
                rows=rows,
                total=total,
                extra=_add_ad_warnings(
                    {"email": email},
                    fio=fio, email=email,
                    ad_found=ad_found, ad_active=ad_active, ad_locked=ad_locked,
                    login=ad_user.get("login") if ad_user else None,
                ),
            )
            return json.dumps(payload, ensure_ascii=False)

        # ── forwarding (specific user) ──────────────────────────
        elif query_type == "forwarding":
            mb_raw = run_or_not_found([
                ("Get-Mailbox", {"Identity": email}),
                ("Select-Object", {"Property": [
                    "ForwardingSmtpAddress", "ForwardingAddress",
                    "DeliverToMailboxAndForward",
                ]}),
            ], context=f"fwd {email}")
            mb = as_list(mb_raw)[0] if mb_raw else None
            if mb is None:
                return mailbox_missing_response(email, fio, ad_active)

            forward_to = mb.get("ForwardingSmtpAddress") or mb.get("ForwardingAddress")
            data = {
                "email": email,
                "ad_account_found": ad_found,
                "ad_account_active": ad_active,
                "ad_account_locked": ad_locked,
                "forwarding_enabled": bool(forward_to),
                "forward_to": forward_to,
                "keep_copy_in_mailbox": bool(mb.get("DeliverToMailboxAndForward")),
            }
            data = _add_ad_warnings(
                data,
                fio=fio, email=email,
                ad_found=ad_found, ad_active=ad_active, ad_locked=ad_locked,
                login=ad_user.get("login") if ad_user else None,
            )
            return json.dumps(data, ensure_ascii=False)

        # ── client_access (specific user) ──────────────────────
        elif query_type == "client_access":
            cas_raw = run_or_not_found([
                ("Get-CASMailbox", {"Identity": email}),
                ("Select-Object", {"Property": [
                    "ActiveSyncEnabled", "OWAEnabled", "MAPIEnabled",
                    "ImapEnabled", "PopEnabled",
                ]}),
            ], context=f"cas {email}")
            cas = as_list(cas_raw)[0] if cas_raw else None
            if cas is None:
                return mailbox_missing_response(email, fio, ad_active)

            data = {
                "email": email,
                "ad_account_found": ad_found,
                "ad_account_active": ad_active,
                "ad_account_locked": ad_locked,
                "active_sync_enabled": bool(cas.get("ActiveSyncEnabled")),
                "owa_enabled": bool(cas.get("OWAEnabled")),
                "mapi_enabled": bool(cas.get("MAPIEnabled")),
                "imap_enabled": bool(cas.get("ImapEnabled")),
                "pop_enabled": bool(cas.get("PopEnabled")),
            }
            data = _add_ad_warnings(
                data,
                fio=fio, email=email,
                ad_found=ad_found, ad_active=ad_active, ad_locked=ad_locked,
                login=ad_user.get("login") if ad_user else None,
            )
            return json.dumps(data, ensure_ascii=False)

        # ── last_logon (specific user) — только время, без IP ──
        elif query_type == "last_logon":
            try:
                stat_raw = run_cmdlets([
                    ("Get-MailboxStatistics", {"Identity": email}),
                    ("Select-Object", {"Property": [
                        "LastLogonTime", "LastLoggedOnUserAccount",
                    ]}),
                ])
                stat = as_list(stat_raw)[0] if stat_raw else {}
            except Exception as e:
                msg = str(e).lower()
                if "couldn't be found" in msg or "не найден" in msg:
                    return mailbox_missing_response(email, fio, ad_active)
                logger.warning("Get-MailboxStatistics for last_logon failed: %s", e)
                stat = {}

            data = {
                "email": email,
                "ad_account_found": ad_found,
                "ad_account_active": ad_active,
                "ad_account_locked": ad_locked,
                "last_logon_time": stat.get("LastLogonTime") or "Нет данных",
                "last_logged_on_user_account": stat.get("LastLoggedOnUserAccount") or "",
                "note": "Exchange хранит только время входа. IP-адрес в Exchange "
                        "недоступен — требуется парсинг IIS-логов (W3SVC1).",
            }
            data = _add_ad_warnings(
                data,
                fio=fio, email=email,
                ad_found=ad_found, ad_active=ad_active, ad_locked=ad_locked,
                login=ad_user.get("login") if ad_user else None,
            )
            return json.dumps(data, ensure_ascii=False, default=str)

        else:
            return json.dumps({"error": f"Неизвестный query_type: {query_type}"},
                              ensure_ascii=False)

    except Exception as e:
        logger.exception("get_exchange_mailbox_info failed")
        return json.dumps({
            "error": "Не удалось получить данные из Exchange. "
                     "Это временная ошибка инфраструктуры.",
            "error_type": "infrastructure",
            "retry_suggested": True,
            "instruction_for_assistant": (
                "Это временная ошибка Exchange (не «объект не найден»). "
                "Сообщи пользователю: «Не удалось получить данные из Exchange, "
                "попробуйте ещё раз через минуту». "
                "НЕ повторяй предыдущий ответ — вопрос был другой."
            ),
            "technical_details": str(e)[:300],
        }, ensure_ascii=False)