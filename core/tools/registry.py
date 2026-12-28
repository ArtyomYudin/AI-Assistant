# core/tools/registry.py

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

from dataclasses import dataclass, field as _field
from typing import Tuple

from core.tools.weather_tool import WEATHER_TOOLS, get_weather
from .wifi_status_tool.tool import WIFI_STATUS_TOOL, get_wifi_overview
from .exchange_mailbox_tool.tool import EXCHANGE_MAILBOX_TOOL, get_exchange_mailbox_info
from .gateway_status_tool.tool import GATEWAY_STATUS_TOOL, check_gateway_status
from .mail_audit_tool import check_mail_logs, MAIL_AUDIT_TOOL

# Все схемы, которые передаём в LLM
ALL_TOOLS = [
    # *WEATHER_TOOLS,
    *MAIL_AUDIT_TOOL,
    *GATEWAY_STATUS_TOOL,
    *EXCHANGE_MAILBOX_TOOL,
    *WIFI_STATUS_TOOL,
]


# Имена → вызываемые функции
TOOL_REGISTRY = {
    "get_weather": get_weather,
    "check_mail_logs": check_mail_logs,
    "check_gateway_status": check_gateway_status,
    "get_exchange_mailbox_info": get_exchange_mailbox_info,
    "get_wifi_overview": get_wifi_overview
    # "search_knowledge_base": search_knowledge_base,
    # "lookup_vlan": lookup_vlan,
}


@dataclass(frozen=True)
class ToolArgMeta:
    """
    Метаданные для валидации/санитизации аргументов инструмента.

    - email_args   — args, значения которых — email-адреса. 8B-модель
                    иногда транслитерирует, вставляет пробелы. Санитайзер
                    берёт канонический email из user_query.
    - subject_args — args, значения которых — «субъект» (email / логин / ФИО).
                    Перед вызовом инструмента валидируются: если router
                    подставил слово из ответа пользователя («личный»,
                    «общий», «да») как субъект — tool_calls отбрасываются.
    """
    email_args: Tuple[str, ...] = ()
    subject_args: Tuple[str, ...] = ()
    accepts_user_query: bool = False


# Метаданные per-tool. Tool'ы без специальных args — не указываются.
# Добавляете новый tool с email/subject → добавьте сюда одну запись.
TOOL_META: dict[str, ToolArgMeta] = {
    "check_mail_logs": ToolArgMeta(
        email_args=("sender", "recipient"),
        subject_args=("sender", "recipient"),
        accepts_user_query=True,
    ),
    "get_exchange_mailbox_info": ToolArgMeta(
        email_args=("user_identifier",),   # email нормализуется, ФИО пройдёт как есть
        subject_args=("user_identifier",),
    ),
}


def get_email_arg_keys(tool_name: str) -> Tuple[str, ...]:
    """Args с email-значениями для санитизации."""
    meta = TOOL_META.get(tool_name)
    return meta.email_args if meta else ()


def get_subject_arg_keys(tool_name: str) -> Tuple[str, ...]:
    """Args с субъектными значениями для валидации."""
    meta = TOOL_META.get(tool_name)
    return meta.subject_args if meta else ()


def tool_accepts_user_query(tool_name: str) -> bool:
    meta = TOOL_META.get(tool_name)
    return meta.accepts_user_query if meta else False
