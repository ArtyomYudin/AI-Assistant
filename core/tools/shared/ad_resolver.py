# core/tools/shared/ad_resolver.py
import logging
from datetime import datetime, timedelta
from typing import Any
from ldap3 import Server, Connection, SUBTREE
from ldap3.utils.conv import escape_filter_chars

from ..exchange_mailbox_tool.config import AD_URI, AD_BASE_DN, SVC_USER, SVC_PASS

logger = logging.getLogger(__name__)

_SERVER: Server | None = None


def _get_server() -> Server:
    global _SERVER
    if _SERVER is None:
        _SERVER = Server(AD_URI, get_info="SCHEMA")
    return _SERVER


def filetime_to_dt(ft: Any) -> str | None:
    if ft is None:
        return None
    try:
        v = int(ft)
    except (TypeError, ValueError):
        return str(ft)
    if v <= 0:
        return None
    return (datetime(1601, 1, 1) + timedelta(microseconds=v / 10)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def _to_pwd_set_str(raw: Any) -> str:
    if isinstance(raw, datetime):
        return raw.strftime("%Y-%m-%d %H:%M:%S")
    return filetime_to_dt(raw) or "Никогда"


def resolve_ad_user(identifier: str) -> dict:
    """Находит пользователя в AD по ФИО, логину или email."""
    safe_id = escape_filter_chars(identifier.strip())

    with Connection(_get_server(), user=SVC_USER, password=SVC_PASS,
                    auto_bind=True) as conn:
        search_filter = (
            f"(&(objectCategory=person)(objectClass=user)"
            f"(|(mail={safe_id})(sAMAccountName={safe_id})(displayName=*{safe_id}*)))"
        )
        conn.search(
            search_base=AD_BASE_DN,
            search_filter=search_filter,
            search_scope=SUBTREE,
            attributes=["displayName", "sAMAccountName", "mail",
                        "proxyAddresses",          # для алиасов
                        "userAccountControl", "pwdLastSet", "lockoutTime"],
            size_limit=20,
        )

        if not conn.entries:
            return {"error": f"Пользователь '{identifier}' не найден в Active Directory."}

        if len(conn.entries) > 1:
            return {
                "error": "Найдено несколько сотрудников. Уточните, кто имеется в виду.",
                "candidates": [f"{e.displayName} ({e.mail})" for e in conn.entries],
            }

        entry = conn.entries[0]
        uac = int(entry.userAccountControl.value)

        # proxyAddresses: ["SMTP:yudin@...", "smtp:y.yudin@...", ...]
        # SMTP: (uppercase) = primary, smtp: = alias
        aliases = []
        proxy_raw = entry.proxyAddresses.value or []
        for p in (proxy_raw if isinstance(proxy_raw, list) else [proxy_raw]):
            s = str(p)
            if s.upper().startswith("SMTP:"):
                local = s.split(":", 1)[1]
                if local and local.lower() != (str(entry.mail) if entry.mail else "").lower():
                    aliases.append(local)

        return {
            "fio": str(entry.displayName) if entry.displayName else "",
            "login": str(entry.sAMAccountName) if entry.sAMAccountName else "",
            "email": str(entry.mail) if entry.mail else None,
            "aliases": aliases,
            "is_active": not bool(uac & 2),
            "is_locked": int(entry.lockoutTime.value or 0) > 0,
            "password_last_set": _to_pwd_set_str(entry.pwdLastSet.value),
        }


def list_ad_users() -> list[dict]:
    """Все пользователи AD — для mass-отчёта status_and_password."""
    with Connection(_get_server(), user=SVC_USER, password=SVC_PASS,
                    auto_bind=True) as conn:
        # P3.10: paged_search вместо size_limit=1000 (иначе молча теряем >1000)
        result = []
        entries = conn.extend.standard.paged_search(
            search_base=AD_BASE_DN,
            search_filter="(&(objectCategory=person)(objectClass=user))",
            search_scope=SUBTREE,
            attributes=["displayName", "sAMAccountName", "mail",
                        "userAccountControl", "pwdLastSet"],
            paged_size=500,
            generator=False,
        )
        for e in entries:
            if e.get("type") != "searchResEntry":
                continue
            attrs = e.get("attributes", {})
            uac = int(attrs.get("userAccountControl") or 0)
            result.append({
                "display_name": str(attrs.get("displayName") or ""),
                "login": str(attrs.get("sAMAccountName") or ""),
                "email": str(attrs.get("mail") or ""),
                "is_active": not bool(uac & 2),
                "pwd_set": _to_pwd_set_str(attrs.get("pwdLastSet")),
            })
        return result