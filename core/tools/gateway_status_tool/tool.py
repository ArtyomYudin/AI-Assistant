# core/tools/gateway_status_tool/tool.py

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

import json
import logging

from core.tools.gateway_status_tool.parser import parse_queue, parse_mynetworks, parse_health
from core.tools.mail_audit_tool.client import _get_client

logger = logging.getLogger(__name__)


# GATEWAY_STATUS_TOOL = [
#     {
#         "type": "function",
#         "function": {
#             "name": "check_gateway_status",
#             "description": (
#                 "Проверяет ТЕКУЩЕЕ состояние почтового шлюза (Postfix/Ingrid): "
#                 "очередь, доверенные сети, службы. "
#                 "НЕ используй для: поиска конкретных писем в истории (это "
#                 "check_mail_logs), размера/прав/переадресации ящиков или статуса "
#                 "УЗ (это get_exchange_mailbox_info). "
#                 "Если вопрос про конкретное письмо «приходило ли / от кого / почему "
#                 "не дошло» — это НЕ текущее состояние, а история → check_mail_logs.\n"
#                 "Используй для вопросов о состоянии сервера прямо сейчас:\n"
#                 "• размер текущей очереди писем на отправку/обработку;\n"
#                 "• список доверенных IP-адресов и подсетей (mynetworks / relay);\n"
#                 "• статус работы служб шлюза (Postfix, Rspamd, Redis)."
#             ),
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "metric": {
#                         "type": "string",
#                         "enum": [
#                             "queue_size",
#                             "trusted_networks",
#                             "services_health",
#                         ],
#                         "description": (
#                             "Тип запрашиваемой информации со шлюза:\n"
#                             "• 'queue_size' — количество писем в очереди на шлюзе прямо сейчас "
#                             "(active, deferred, hold, bounce). Триггеры: «размер очереди», "
#                             "«сколько писем висит», «затор». "
#                             "НЕ для «размер ящика» (это get_exchange_mailbox_info) и не для "
#                             "«сколько писем приходило X» (это check_mail_logs — история).\n"
#                             "• 'trusted_networks' — список IP-адресов и подсетей (mynetworks / "
#                             "relay_hosts), которым разрешена отправка писем через шлюз без "
#                             "авторизации. Триггеры: «каким IP разрешён релей», «кому разрешена "
#                             "отправка без авторизации».\n"
#                             "• 'services_health' — запущены ли службы Postfix / Rspamd / Redis. "
#                             "Триггеры: «работает ли шлюз», «статус служб шлюза». "
#                             "НЕ для «статус УЗ X» (это get_exchange_mailbox_info)."
#                         ),
#                     },
#                     "include_queue_details": {
#                         "type": "boolean",
#                         "default": False,
#                         "description": (
#                             "Актуально только при metric='queue_size'. Если true — возвращает "
#                             "разбивку очереди по доменам-получателям и причины задержки (deferred). "
#                             "Оставляй false, если пользователь спросил просто «какой размер "
#                             "очереди» или «сколько писем в очереди»."
#                         ),
#                     },
#                     "network_filter": {
#                         "type": "string",
#                         "default": "",
#                         "description": (
#                             "Актуально только при metric='trusted_networks'. Необязательный "
#                             "фильтр по IP-адресу, префиксу или подсети (например, '172.30.7', "
#                             "'172.30.7.0/24', '10.115.1.121'). Заполняй ТОЛЬКО если пользователь "
#                             "спросил про конкретный IP или подсеть. В остальных случаях оставляй пустым."
#                         ),
#                     },
#                 },
#                 "required": ["metric"],
#             },
#         },
#     }
# ]
GATEWAY_STATUS_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "check_gateway_status",
            "description": (
                "ТЕКУЩЕЕ состояние почтового шлюза (Postfix/Ingrid) прямо сейчас: "
                "очередь отправки, доверенные сети (mynetworks), статус служб.\n\n"
                
                "ОБЛАСТЬ: почтовый шлюз. Синонимы и сокращения в вопросах: "
                "«шлюз», «gateway», «почтовый шлюз», «Postfix», "
                "«Redis», «mynetworks», «очередь писем», «SMTP-очередь»."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": [
                            "queue_size",
                            "trusted_networks",
                            "services_health",
                        ],
                        "default": "services_health",
                        "description": (
                            "Метрика:\n"
                            "• queue_size — сколько писем висит в очереди шлюза сейчас (затор/очередь)\n"
                            "• trusted_networks — список IP/подсетей (mynetworks), кому разрешён релей без авторизации\n"
                            "• services_health — статус служб шлюза (Postfix, Rspamd, Redis)"
                        ),
                    },
                    "include_queue_details": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Только для metric='queue_size': true — разбивка по доменам и причинам задержки; "
                            "false — если спросили просто размер/количество."
                        ),
                    },
                    "network_filter": {
                        "type": "string",
                        "default": "",
                        "description": (
                            "Только для metric='trusted_networks': фильтр по IP или подсети "
                            "('172.30.7', '10.115.1.121'). Пусто, если спрашивают весь список."
                        ),
                    },
                },
                "required": ["metric"],
            },
        },
    }
]

async def check_gateway_status(
    metric: str,
    include_queue_details: bool = False,
    network_filter: str = "",
) -> str:
    try:
        ssh = _get_client()
        if metric == "queue_size":
            stdout = await ssh.run_gateway_cmd("postfix postqueue -j")
            payload = parse_queue(stdout, include_queue_details)
        elif metric == "trusted_networks":
            stdout = await ssh.run_gateway_cmd("postfix mynetworks")
            payload = parse_mynetworks(stdout, network_filter=network_filter)
        elif metric == "services_health":
            stdout = await ssh.run_gateway_cmd("system health")
            payload = parse_health(stdout)
        else:
            payload = {"error": f"Unknown metric: {metric}"}

    except Exception as e:
        logger.exception("check_gateway_status failed")
        return json.dumps({"error": str(e)}, ensure_ascii=False)

    return json.dumps(payload, ensure_ascii=False)