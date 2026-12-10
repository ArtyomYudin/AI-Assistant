
import asyncio
import logging
import time
from typing import Any

from pysnmp.hlapi.v3arch.asyncio import (
    ContextData,
    CommunityData,
    ObjectIdentity,
    ObjectType,
    SnmpEngine,
    UdpTransportTarget,
    bulk_walk_cmd,
)

from core.tools.shared.email_sanitizer import transliterate_to_latin

logger = logging.getLogger(__name__)

# ── OIDs для Cisco WLC 5508 (AIRESPACE-WIRELESS-MIB, AireOS 8.3) ──
OIDS_AP = {
    "name": "1.3.6.1.4.1.14179.2.2.1.1.3",       # bsnAPName
    "location": "1.3.6.1.4.1.14179.2.2.1.1.4",   # bsnAPLocation
    "status": "1.3.6.1.4.1.14179.2.2.1.1.6",     # bsnAPOperationStatus (1 = associated)
    "model": "1.3.6.1.4.1.14179.2.2.1.1.16",     # bsnAPModel
    "ip": "1.3.6.1.4.1.14179.2.2.1.1.19",        # bsnApIpAddress
}

OIDS_WLAN = {
    "ssid": "1.3.6.1.4.1.14179.2.1.1.1.2",    # bsnDot11EssSsid
    "status": "1.3.6.1.4.1.14179.2.1.1.1.6",  # bsnDot11EssAdminStatus (1 = Enabled)
}

OIDS_CLIENT = {
    "ip": "1.3.6.1.4.1.14179.2.1.4.1.2",         # bsnMobileStationIpAddress
    "user": "1.3.6.1.4.1.14179.2.1.4.1.3",       # bsnMobileStationUserName (логин 802.1X / WebAuth)
    "ap_mac": "1.3.6.1.4.1.14179.2.1.4.1.4",     # bsnMobileStationAPMacAddr
    "ssid": "1.3.6.1.4.1.14179.2.1.4.1.7",       # bsnMobileStationSsid
    "status": "1.3.6.1.4.1.14179.2.1.4.1.9",     # bsnMobileStationStatus (3 = Run)
    "protocol": "1.3.6.1.4.1.14179.2.1.4.1.25",  # bsnMobileStationProtocol
}

# Маппинг протоколов AireOS 8.3 → частотный диапазон
PROTOCOL_TO_BAND = {
    "1": "5GHz",    # dot11a
    "2": "2.4GHz",  # dot11b
    "3": "2.4GHz",  # dot11g
    "6": "2.4GHz",  # dot11n24
    "7": "5GHz",    # dot11n5
    "10": "5GHz",   # dot11ac
}

SSID_GROUPS = [
    {"гостев", "guest", "pub", "public", "free"},
    {"корпорат", "corporate", "corp", "hq", "office", "work", "staff", "internal"},
    {"рабоч", "corporate", "corp", "hq", "office", "work", "staff"},
    {"демо", "demo", "test", "stand"},
]

# ── Кэш в памяти (TTL 20 секунд) ──
_CACHE_TTL = 20.0
_cache_data: dict[str, Any] | None = None
_cache_ts: float = 0.0
_cache_lock = asyncio.Lock()


def _dec_suffix_to_mac(suffix: str) -> str:
    """Конвертирует десятичный суффикс OID ('204.239.72.89.136.22') в 'cc:ef:48:59:88:16'."""
    parts = suffix.split(".")
    if len(parts) == 6 and all(p.isdigit() for p in parts):
        return ":".join(f"{int(p):02x}" for p in parts)
    return suffix.lower()


def _raw_bytes_to_mac(val: Any) -> str:
    """Конвертирует OctetString от pysnmp (0xccef48598816 или hex-строку) в 'cc:ef:48:59:88:16'."""
    raw = bytes(val) if hasattr(val, "__bytes__") else b""
    if len(raw) == 6:
        return ":".join(f"{b:02x}" for b in raw)
    s = str(val).strip().lower()
    if s.startswith("0x") and len(s) == 14:
        hex_str = s[2:]
        return ":".join(hex_str[i:i + 2] for i in range(0, 12, 2))
    return s


async def _snmp_walk(
    engine: SnmpEngine,
    auth: CommunityData,
    transport: UdpTransportTarget,
    base_oid: str,
    *,
    as_mac: bool = False,
) -> dict[str, str]:
    """Асинхронный GETBULK walk по одной ветке OID."""
    rows: dict[str, str] = {}
    prefix_len = len(base_oid) + 1

    async for err_ind, err_stat, _, var_binds in bulk_walk_cmd(
        engine,
        auth,
        transport,
        ContextData(),
        0,
        10,  # Оптимальный max-repetitions для Cisco WLC 5508 (AireOS 8.3)
        ObjectType(ObjectIdentity(base_oid)),
        lexicographicMode=False,
    ):
        if err_ind:
            raise RuntimeError(f"SNMP error ({base_oid}): {err_ind}")
        if err_stat:
            raise RuntimeError(f"SNMP status ({base_oid}): {err_stat.prettyPrint()}")

        for oid, val in var_binds:
            suffix = str(oid)[prefix_len:]
            mac_key = _dec_suffix_to_mac(suffix)
            rows[mac_key] = _raw_bytes_to_mac(val) if as_mac else val.prettyPrint().strip()

    return rows


async def _fetch_wlc_snapshot(host: str, community: str, port: int = 161) -> dict[str, Any]:
    """Собирает полный слепок активных AP и клиентов с контроллера параллельно."""
    engine = SnmpEngine()
    auth = CommunityData(community, mpModel=1)  # SNMPv2c
    transport = await UdpTransportTarget.create((host, port), timeout=2.5, retries=1)

    try:
        tasks = {
            **{f"ap_{k}": _snmp_walk(engine, auth, transport, oid) for k, oid in OIDS_AP.items()},
            **{f"wlan_{k}": _snmp_walk(engine, auth, transport, oid) for k, oid in OIDS_WLAN.items()},
            **{
                f"cl_{k}": _snmp_walk(engine, auth, transport, oid, as_mac=(k == "ap_mac"))
                for k, oid in OIDS_CLIENT.items()
            },
        }
        keys = list(tasks.keys())
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)

        raw: dict[str, dict[str, str]] = {}
        failed: list[str] = []
        for k, r in zip(keys, results):
            if isinstance(r, Exception):
                logger.warning("SNMP walk %s failed: %s", k, r)
                failed.append(k)
                raw[k] = {}
            else:
                raw[k] = r
    finally:
        engine.close_dispatcher()

    # 1. Собираем активные точки доступа (status == '1')
    aps: dict[str, dict[str, Any]] = {}
    for ap_mac, status in raw["ap_status"].items():
        if status != "1":
            continue
        aps[ap_mac] = {
            "ap_mac": ap_mac,
            "ap_name": raw["ap_name"].get(ap_mac, ap_mac),
            "location": raw["ap_location"].get(ap_mac, ""),
            "model": raw["ap_model"].get(ap_mac, ""),
            "ip": raw["ap_ip"].get(ap_mac, ""),
            "clients_count": 0,
        }

    # 2. Собираем активных клиентов (status == '3' — Run)
    clients: list[dict[str, str]] = []
    for cl_mac, status in raw["cl_status"].items():
        if status != "3":
            continue
        ap_mac = raw["cl_ap_mac"].get(cl_mac, "")
        proto = raw["cl_protocol"].get(cl_mac, "")
        band = PROTOCOL_TO_BAND.get(proto, "unknown")
        ssid = raw["cl_ssid"].get(cl_mac, "")
        ip = raw["cl_ip"].get(cl_mac, "")
        user = raw["cl_user"].get(cl_mac, "").strip()
        ap_name = aps[ap_mac]["ap_name"] if ap_mac in aps else ap_mac

        clients.append({
            "user": user,
            "mac": cl_mac,
            "ip": ip,
            "ssid": ssid,
            "band": band,
            "ap_mac": ap_mac,
            "ap_name": ap_name,
        })

    # 3. Собираем все включённые WLAN (SSID) с контроллера, даже если там 0 клиентов
    configured_ssids: list[str] = []
    for wlan_id, status in raw["wlan_status"].items():
        if status == "1":
            ssid_name = raw["wlan_ssid"].get(wlan_id, "")
            if ssid_name:
                configured_ssids.append(ssid_name)

    # return {"aps": aps, "clients": clients}
    return {"aps": aps, "clients": clients, "ssids": sorted(set(configured_ssids)), "failed_oids": failed}


async def get_cached_wlc_snapshot(host: str, community: str, port: int = 161) -> dict[str, Any]:
    """Возвращает слепок с контроллера (с кэшем на 20 секунд)."""
    global _cache_data, _cache_ts
    now = time.monotonic()
    if _cache_data is not None and (now - _cache_ts) < _CACHE_TTL:
        return _cache_data

    async with _cache_lock:
        now = time.monotonic()
        if _cache_data is not None and (now - _cache_ts) < _CACHE_TTL:
            return _cache_data
        snapshot = await _fetch_wlc_snapshot(host, community, port)
        _cache_data = snapshot
        _cache_ts = time.monotonic()
        return snapshot


def _resolve_ssid_filter(requested: str, available_ssids: set[str]) -> tuple[str | None, bool]:
    """Возвращает (resolved_ssid, found). found=False если SSID не существует."""
    if not requested or requested.strip().lower() in ("all", "все", ""):
        return None, True  # без фильтра

    req = requested.strip().lower()
    req_lat = transliterate_to_latin(req)

    for real in available_ssids:
        if real.lower() == req or real.lower() == req_lat:
            return real, True

    for real in available_ssids:
        if req in real.lower() or req_lat in real.lower():
            return real, True

    for group in SSID_GROUPS:
        if any(alias in req or alias in req_lat for alias in group):
            for real in available_ssids:
                real_low = real.lower()
                if any(alias in real_low for alias in group):
                    return real, True

    # Не найден — возвращаем как есть, но помечаем
    return req_lat, False

async def query_wifi_overview(
    *,
    host: str,
    community: str,
    ssid: str = "all",
    ap_filter: str = "",
    band: str = "all",
    count_only: bool = True,
) -> dict[str, Any]:
    """Основная функция для вызова из инструмента get_wifi_overview."""
    snapshot = await get_cached_wlc_snapshot(host, community)
    all_aps: dict[str, dict[str, Any]] = {k: dict(v) for k, v in snapshot["aps"].items()}
    all_clients: list[dict[str, str]] = snapshot["clients"]

    available_ssids = set(snapshot.get("ssids", [])) | {c["ssid"] for c in all_clients if c["ssid"]}
    target_ssid, ssid_found = _resolve_ssid_filter(ssid, available_ssids)

    # Нормализуем ap_filter (если модель передала транслит 'Медиа' -> 'media')
    ap_query = transliterate_to_latin(ap_filter.strip()).lower() if ap_filter else ""

    # Фильтруем точки доступа (если задан ap_filter)
    if ap_query:
        filtered_aps = {
            mac: ap
            for mac, ap in all_aps.items()
            if ap_query in ap["ap_name"].lower() or ap_query in ap["location"].lower()
        }
        ap_filter_found = len(filtered_aps) > 0
    else:
        filtered_aps = all_aps
        ap_filter_found = True

    # Инициализируем счётчики по SSID.
    # Если SSID найден — только он. Если не найден (ssid_found=False) —
    # все реальные SSID, чтобы не было фейкового ключа 'corporate': 0
    # вперемешку с реальными Guest/HQ.
    filtered_clients: list[dict[str, str]] = []
    if target_ssid and ssid_found:
        clients_by_ssid: dict[str, int] = {target_ssid: 0}
    else:
        clients_by_ssid = {s: 0 for s in sorted(available_ssids)}
    clients_by_band: dict[str, int] = {"2.4GHz": 0, "5GHz": 0}

    for cl in all_clients:
        if ap_query and cl["ap_mac"] not in filtered_aps:
            continue
        # Фильтр по SSID работает только если SSID найден
        if target_ssid and ssid_found and cl["ssid"].lower() != target_ssid.lower():
            continue
        if band in ("2.4GHz", "5GHz") and cl["band"] != band:
            continue

        filtered_clients.append(cl)
        clients_by_ssid[cl["ssid"]] = clients_by_ssid.get(cl["ssid"], 0) + 1
        if cl["band"] in clients_by_band:
            clients_by_band[cl["band"]] += 1

        if cl["ap_mac"] in filtered_aps:
            filtered_aps[cl["ap_mac"]]["clients_count"] += 1

    # Сортируем точки по убыванию числа клиентов
    sorted_aps = sorted(
        filtered_aps.values(),
        key=lambda x: x["clients_count"],
        reverse=True,
    )

    # ── Fallback: фильтр по AP не нашёл — отдаём полные данные контроллера ──
    # Иначе клиент увидит «0 клиентов везде» и решит, что Wi-Fi лежит.
    filter_applied = True
    if ap_query and not ap_filter_found:
        filter_applied = False
        # Пересчитываем полную картину
        clients_by_ssid = {s: 0 for s in sorted(available_ssids)}
        clients_by_band = {"2.4GHz": 0, "5GHz": 0}
        full_aps = {mac: dict(ap) for mac, ap in all_aps.items()}
        for ap in full_aps.values():
            ap["clients_count"] = 0
        for cl in all_clients:
            clients_by_ssid[cl["ssid"]] = clients_by_ssid.get(cl["ssid"], 0) + 1
            if cl["band"] in clients_by_band:
                clients_by_band[cl["band"]] += 1
            if cl["ap_mac"] in full_aps:
                full_aps[cl["ap_mac"]]["clients_count"] += 1
        sorted_aps = sorted(
            full_aps.values(),
            key=lambda x: x["clients_count"],
            reverse=True,
        )
        filtered_clients = all_clients

    result: dict[str, Any] = {
        "total_aps_on_controller": len(all_aps),
        "total_clients_on_controller": len(all_clients),
        "active_aps_count": len(sorted_aps),
        "total_clients": len(filtered_clients),
        "applied_filters": {
            "ssid": target_ssid or "all",
            "ssid_found": ssid_found,
            "ap_filter": ap_filter or None,
            "ap_filter_found": ap_filter_found,
            "filter_applied": filter_applied,
            "band": band,
        },
        "available_ssids": sorted(available_ssids),
        "clients_by_ssid": clients_by_ssid,
        "clients_by_band": clients_by_band,
        "access_points": sorted_aps,
        "failed_oids": snapshot.get("failed_oids", []),
        "partial_data": bool(snapshot.get("failed_oids")),
    }

    if not count_only:
        result["clients"] = filtered_clients

    return result
