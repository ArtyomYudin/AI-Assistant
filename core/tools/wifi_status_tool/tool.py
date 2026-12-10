import json
import logging
import os
from typing import Any

from ..context import attach_table
from .client import query_wifi_overview

logger = logging.getLogger(__name__)

WLC_HOST = os.getenv("CISCO_WLC_HOST", "172.21.63.10")
WLC_COMMUNITY = os.getenv("CISCO_WLC_COMMUNITY", "CenterInform")


WIFI_STATUS_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "get_wifi_overview",
            "description": (
                "Wi-Fi сеть с контроллера Cisco WLC 5508 прямо сейчас: "
                "active_aps_count (активные точки), total_clients (MAC-устройства Wi-Fi), "
                "clients_by_ssid (по сетям), clients_by_band (2.4/5 GHz), "
                "access_points (точки: ap_name, model, location, ip, clients_count), "
                "clients (MAC-устройства, только при count_only=false).\n\n"
                "Когда использовать:\n"
                "• «сколько Wi-Fi клиентов», «сколько точек доступа», "
                "«какая нагрузка на AP», «статус Wi-Fi», «кто подключён к Wi-Fi».\n"
                "• «клиенты» в этом инструменте — MAC-устройства Wi-Fi.\n\n"
                "Смежные вопросы:\n"
                "• почтовые клиенты OWA/ActiveSync/MAPI/IMAP → get_exchange_mailbox_info (query_type='client_access')\n"
                "• очередь писем и статус почтового шлюза → check_gateway_status\n"
                "• история конкретных писем → check_mail_logs\n\n"
                "Правила аргументов:\n"
                "• Общие вопросы («сколько точек», «сколько клиентов») — count_only=true, фильтры пустые.\n"
                "• Имена точек (ap_filter) и SSID — латиницей."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ssid": {
                        "type": "string",
                        "default": "all",
                        "description": (
                            "Фильтр по Wi-Fi сети (SSID): 'all' (по умолчанию — все сети), "
                            "точное имя сети латиницей или тип сети из вопроса ('guest', 'hq', 'demo', 'корпоративная', 'гостевая')."
                        ),
                    },
                    "ap_filter": {
                        "type": "string",
                        "description": (
                            "Фильтр по имени точки доступа или локации (подстрока без учёта регистра, на латинице: "
                            "'LLn-162', 'Media', 'APccef'). Пусто, если вопрос обо всей сети."
                        ),
                    },
                    "band": {
                        "type": "string",
                        "enum": ["all", "2.4GHz", "5GHz"],
                        "default": "all",
                        "description": "Диапазон: 'all' (по умолчанию), '2.4GHz' или '5GHz'.",
                    },
                    "count_only": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "true (дефолт) — сводка и таблица точек доступа. "
                            "Используй для ЛЮБЫХ вопросов со словом «сколько», «статус», «нагрузка», "
                            "а также «сколько клиентов на точке X» — это тоже true, "
                            "фильтр точки идёт через ap_filter, а не через count_only=false.\n"
                            "false — ТОЛЬКО для «покажи клиентов», «список устройств», "
                            "«кто подключён», «какие MAC» — когда пользователь явно просит "
                            "перечислить MAC-адреса, а не число."
                        ),
                    },
                },
                "required": [],
            },
        },
    }
]


async def get_wifi_overview(
    ssid: str = "all",
    ap_filter: str = "",
    band: str = "all",
    count_only: bool = True,
) -> str:
    """Обработчик инструмента get_wifi_overview с нативным attach_table."""
    try:
        data = await query_wifi_overview(
            host=WLC_HOST,
            community=WLC_COMMUNITY,
            ssid=ssid,
            ap_filter=ap_filter,
            band=band,
            count_only=count_only,
        )
    except Exception as e:
        logger.exception("Cisco WLC query failed: %s", e)
        return json.dumps(
            {"error": f"Не удалось опросить контроллер Cisco WLC ({WLC_HOST}): {e}"},
            ensure_ascii=False,
        )

    aps = data.get("access_points", [])
    clients = data.get("clients", [])

    # ── Сценарий 1: Запрошен сырой список клиентов/MAC (count_only=False) ──
    if not count_only:
        rows = [
            [
                c.get("mac", ""),
                c.get("ip", "") or "—",
                c.get("ssid", ""),
                c.get("band", ""),
                c.get("ap_name", ""),
            ]
            for c in clients
        ]
        if rows:
            attach_table(
                title="Подключённые Wi-Fi клиенты",
                headers=["MAC-адрес", "IP-адрес", "Сеть (SSID)", "Диапазон", "Точка доступа"],
                rows=rows,
                max_rows=200,
                total_available=len(rows),
            )

        # ── Условные пояснения (те же, что в count_only=true) ──
        filters = data["applied_filters"]
        notes: list[str] = []

        if not filters.get("ssid_found", True):
            notes.append(
                f"SSID {filters['ssid']!r} не найден. Сообщи пользователю, "
                f"что такой сети нет, и перечисли available_ssids: "
                f"{data['available_ssids']}. clients_by_ssid относится ко всем сетям."
            )
        if not filters.get("ap_filter_found", True):
            notes.append(
                f"Точка {filters['ap_filter']!r} не найдена на контроллере "
                f"(всего {data['total_aps_on_controller']} AP). "
                f"Сообщи пользователю, что такой точки нет — это НЕ «0 клиентов», "
                f"а «точки не существует»."
            )
        if data.get("partial_data"):
            notes.append(
                f"Часть SNMP-данных недоступна: {data.get('failed_oids')}. "
                f"Некоторые поля могут быть пустыми — это сбой, а не отсутствие данных."
            )

        _base = (
            f"Всего на контроллере: {data['total_aps_on_controller']} AP, "
            f"{data['total_clients_on_controller']} клиентов. "
            f"После фильтров: {data['active_aps_count']} AP, {data['total_clients']} клиентов, "
            f"в таблице {len(rows)} клиентов."
            if rows else
            f"Всего на контроллере: {data['total_aps_on_controller']} AP, "
            f"{data['total_clients_on_controller']} клиентов. "
            f"После фильтров: 0 клиентов. Таблицы нет."
        )
        _instruction = _base + ("\n\n" + "\n\n".join(notes) if notes else "")

        return json.dumps(
            {
                "total_aps_on_controller": data["total_aps_on_controller"],
                "total_clients_on_controller": data["total_clients_on_controller"],
                "active_aps_count": data["active_aps_count"],
                "total_clients": data["total_clients"],
                "applied_filters": filters,
                "available_ssids": data["available_ssids"],
                "clients_by_ssid": data["clients_by_ssid"],
                "clients_by_band": data["clients_by_band"],
                "shown_in_table": len(rows),
                "truncated": len(rows) > 200,
                "failed_oids": data.get("failed_oids", []),
                "partial_data": data.get("partial_data", False),
                "table_attached": bool(rows),
                "instruction_for_assistant": _instruction,
            },
            ensure_ascii=False,
        )

    # ── Сценарий 2: Сводка и статистика по точкам доступа (count_only=True) ──
    ap_rows = [
        [
            ap.get("ap_name", ""),
            ap.get("location", "") or "—",
            ap.get("ip", ""),
            ap.get("model", ""),
            ap.get("clients_count", 0),
        ]
        for ap in aps
    ]
    if ap_rows:
        attach_table(
            title="Точки доступа Wi-Fi",
            headers=["Точка доступа", "Локация", "IP-адрес", "Модель", "Клиентов"],
            rows=ap_rows,
            max_rows=200,
            total_available=len(ap_rows),
        )

    # В контекст LLM отдаём только сводку и топ-5 загруженных точек
    top_5_aps = [
        {
            "ap_name": ap["ap_name"],
            "location": ap["location"],
            "clients_count": ap["clients_count"],
        }
        for ap in aps[:5]
    ]

    # ── Условные пояснения для модели ──
    filters = data["applied_filters"]
    notes: list[str] = []

    if not filters.get("ssid_found", True):
        notes.append(
            f"SSID {filters['ssid']!r} не найден на контроллере. "
            f"Сообщи пользователю, что такой сети нет, и перечисли "
            f"доступные: {data['available_ssids']}. "
            f"Данные clients_by_ssid относятся ко всем сетям."
        )
    if not filters.get("ap_filter_found", True):
        notes.append(
            f"Точка {filters['ap_filter']!r} не найдена на контроллере. "
            f"filter_applied=false — данные в JSON относятся ко ВСЕМ "
            f"{data['total_aps_on_controller']} точкам и "
            f"{data['total_clients_on_controller']} клиентам контроллера, "
            f"а не к фильтру. Сообщи пользователю, что такой точки нет, "
            f"и приведи общую картину по Wi-Fi."
        )
    if data.get("partial_data"):
        notes.append(
            f"Часть SNMP-данных недоступна: {data.get('failed_oids')}. "
            f"Некоторые колонки могут быть пустыми — это сбой, а не реальное отсутствие."
        )

    _base_instruction = (
        f"Всего на контроллере: {data['total_aps_on_controller']} AP, "
        f"{data['total_clients_on_controller']} клиентов. "
        f"После фильтров: {data['active_aps_count']} AP, {data['total_clients']} клиентов. "
        "Сообщи сводку: сколько точек, сколько клиентов, "
        "разбивка по SSID/диапазонам, топ-3 загруженных из top_loaded_aps. "
        "Полный список точек — в прикреплённой таблице."
    )
    _instruction = _base_instruction + (
        "\n\n" + "\n\n".join(notes) if notes else ""
    )

    return json.dumps(
        {
            "total_aps_on_controller": data["total_aps_on_controller"],
            "total_clients_on_controller": data["total_clients_on_controller"],
            "active_aps_count": data["active_aps_count"],
            "total_clients": data["total_clients"],
            "applied_filters": filters,
            "available_ssids": data["available_ssids"],
            "clients_by_ssid": data["clients_by_ssid"],
            "clients_by_band": data["clients_by_band"],
            "top_loaded_aps": top_5_aps,
            "failed_oids": data.get("failed_oids", []),
            "partial_data": data.get("partial_data", False),
            "table_attached": bool(ap_rows),
            "instruction_for_assistant": _instruction,
        },
        ensure_ascii=False,
    )