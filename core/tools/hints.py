# core/tools/hints.py

"""Per-tool извлечение «темы» из args вызова.

Hint — это «о чём был прошлый tool_call», а НЕ «какие args копировать».
Модель должна использовать его для разрешения follow-up вопросов
(«а у Тищенко?» → тот же query_type), НЕ для копирования субъекта.

Правило: в hint попадают только «типовые» параметры (enum, статус,
период, флаги). НЕ попадают: user_identifier, sender, recipient, email,
IP — то, что относится к конкретному субъекту и не должно мигрировать.
"""

from typing import Any


def _format_simple(args: dict[str, Any], keys: tuple[str, ...]) -> str:
    parts = []
    for k in keys:
        v = args.get(k)
        # Скрываем пустые/дефолтные значения — они не несут информации
        if v is None or v == "" or v is False or v == "all" or v == 15:
            continue
        parts.append(f"{k}={v!r}")
    return ", ".join(parts)


# Per-tool экстракторы. Ключ — имя tool'а. Значение — функция,
# которая возвращает строку «args_str» для hint.
TOOL_HINT_EXTRACTORS: dict[str, callable] = {
    # exchange: тема — query_type. user_identifier НЕ включаем (это субъект).
    "get_exchange_mailbox_info": lambda args: _format_simple(
        args, ("query_type",)
    ),
    # gateway: тема — metric.
    "check_gateway_status": lambda args: _format_simple(
        args, ("metric",)
    ),
    # mail_audit: тема — status_filter, period, count_only, include_rspamd.
    # sender/recipient/limit НЕ включаем — это субъект и объём,
    # их нельзя копировать в следующий вопрос.
    "check_mail_logs": lambda args: _format_simple(
        args, ("status_filter", "period", "count_only", "include_rspamd")
    ),
}


def format_tool_hint(tool_name: str, args: dict[str, Any]) -> str | None:
    """Возвращает строку-подсказку для tool_check или None, если
    инструмент не зарегистрирован или args пустые."""
    extractor = TOOL_HINT_EXTRACTORS.get(tool_name)
    if not extractor:
        return None
    args_str = extractor(args or {})
    if not args_str:
        return None
    return f"{tool_name}({args_str})"