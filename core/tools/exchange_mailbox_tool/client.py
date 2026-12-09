# core/tools/exchange_mailbox_tool/client.py
import logging
from datetime import datetime
from typing import Any

from pypsrp.powershell import PowerShell, RunspacePool
from pypsrp.exceptions import WinRMTransportError, WSManFaultError
from requests import RequestException

from .config import wsman, EXCHANGE_HOST, WSMAN_CONFIGURATION

logger = logging.getLogger(__name__)

_pool: RunspacePool | None = None


def _new_pool() -> RunspacePool:
    pool = RunspacePool(
        wsman,
        min_runspaces=1,
        max_runspaces=3,
        configuration_name=WSMAN_CONFIGURATION,
    )
    pool.open()
    logger.info(
        "Exchange RunspacePool opened (host=%s, config=%s, mode=NoLanguage)",
        EXCHANGE_HOST, WSMAN_CONFIGURATION,
    )
    return pool


def _get_pool() -> RunspacePool:
    """Lazy-init + reconnect при мёртвом пуле"""
    global _pool
    if _pool is None:
        _pool = _new_pool()
        return _pool
    # лёгкая проверка жизни: pypsrp держит .state ("opened"/"closed")
    state = getattr(_pool, "state", "opened")
    if state in ("closed", "broken"):
        logger.warning("Exchange RunspacePool state=%s — reconnecting", state)
        try:
            _pool.close()
        except Exception:
            pass
        _pool = _new_pool()
    return _pool


def _normalize(obj: Any) -> Any:
    """Рекурсивно разворачивает pypsrp-обёртки в plain Python.

      Применяется к результату ps.invoke() в run_cmdlets. Без неё
      pypsrp отдаёт PSObject/GenericComplexObject, у которых нет .get() —
      код в tool.py падает с AttributeError.

      Правила (порядок важен):
        1. primitives (str/int/float/bool/None) → как есть
        2. datetime → "%Y-%m-%d %H:%M:%S"
        3. list/tuple → рекурсия
        4. dict → рекурсия по значениям
        5. leaf .NET-объекты (adapted_properties со скалярными значениями)
           → ToString(): "CentrInformDB01", "10 GB (10737418240 bytes)",
           "Unlimited". Это ADObjectId / ByteQuantifiedSize / Unlimited.
           Без этой ветки Database уходит в Get-MailboxDatabase как dict
           и падает с "Cannot create object DatabaseIdParameter".
        6. PSCustomObject (extended_properties, например Mailbox после
           Select-Object) → dict с рекурсивной нормализацией значений.
        7. Fallback: любой другой объект с ToString → строка.
        8. Иначе str(obj) — чтобы json.dumps не падал.
    """
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, datetime):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, (list, tuple)):
        return [_normalize(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items()}

    adapted = getattr(obj, "adapted_properties", None)
    extended = getattr(obj, "extended_properties", None)

    if adapted:
        is_leaf = all(
            not hasattr(v, "adapted_properties")
            and not hasattr(v, "extended_properties")
            for v in adapted.values()
        )
        if is_leaf:
            to_string = getattr(obj, "ToString", None)
            if callable(to_string):
                try:
                    result = to_string()
                    if result is not None and str(result).strip():
                        return result
                except Exception:
                    pass

    # ── PSCustomObject / GenericComplexObject → dict ──
    # <MS> в PSRP → extended_properties (Select-Object).
    # <Props> в PSRP → adapted_properties (leaf-объекты, не прошли выше).
    # Мерж обязателен: top-level Mailbox приходит как adapted={} + extended={...}.
    if adapted or extended:
        merged: dict[str, Any] = {}
        for props in (adapted, extended):
            if not props:
                continue
            try:
                items_iter = props.items()
            except AttributeError:
                continue
            for k, v in items_iter:
                if k not in merged:
                    merged[k] = _normalize(v)
        # ── Exchange-обёртки после Select-Object ──
        # ByteQuantifiedSize через Select-Object приходит как PSCustomObject
        # {IsUnlimited: bool, Value: "30.39 MB (...)"} БЕЗ ToString.
        # tool.py ожидает строку, а не dict — иначе free_space сломается.
        if "IsUnlimited" in merged and "Value" in merged:
            return merged["Value"]

        # ADObjectId / ADRecipient через Select-Object — {RawIdentity,
        # SecurityIdentifier, ...}. Возвращаем RawIdentity (человекочитаемое
        # имя, например "NT AUTHORITY\SELF" или "n.orlov@center-inform.ru").
        if "RawIdentity" in merged:
            return str(merged["RawIdentity"])

        # SmtpAddress после Select-Object → {Length, Local, Domain, Address, ...}
        if "Address" in merged and "Domain" in merged:
            return str(merged["Address"] or "")

        return merged


    # ── Fallback ToString для прочих обёрток ──
    to_string = getattr(obj, "ToString", None)
    if callable(to_string):
        try:
            return to_string()
        except Exception:
            pass

    return str(obj)


def run_cmdlets(
    steps: list[tuple[str, dict | None]],
    *,
    error_if_none: bool = False,
    _retry: bool = True,
) -> Any:
    global _pool
    ps = PowerShell(_get_pool())

    for cmdlet_name, params in steps:
        ps.add_cmdlet(cmdlet_name)
        for k, v in (params or {}).items():
            if isinstance(v, bool):
                ps.add_parameter(k, v)
            elif v is not None:
                ps.add_parameter(k, v)

    try:
        output = ps.invoke()
    except (WinRMTransportError, WSManFaultError, RequestException) as e:
        # WSManFaultError с "shell was not found" — транзиентный сбой:
        # наш RunspacePool умер на сервере (ShellId устарел), но сам
        # Exchange жив. Сбрасываем пул и ретраим один раз с новым.
        logger.warning(
            "Exchange transport error (%s) — resetting pool: %s",
            type(e).__name__, e,
        )
        try:
            if _pool:
                _pool.close()
        except Exception:
            pass
        _pool = None

        if _retry:
            logger.info("retrying run_cmdlets with fresh RunspacePool")
            return run_cmdlets(
                steps, error_if_none=error_if_none, _retry=False,
            )
        raise RuntimeError(f"Exchange transport error: {e}") from e

    if ps.had_errors:
        errors = "; ".join([str(e) for e in ps.streams.error])
        raise RuntimeError(f"Exchange PS Error: {errors}")

    items = [_normalize(x) for x in output] if output else []
    if not items:
        if error_if_none:
            raise RuntimeError("Exchange вернул пустой результат")
        return None
    return items[0] if len(items) == 1 else items


async def close_pool():
    global _pool
    if _pool is not None:
        try:
            _pool.close()
        except Exception:
            pass
        _pool = None