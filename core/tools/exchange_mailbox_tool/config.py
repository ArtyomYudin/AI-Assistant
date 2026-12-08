# core/tools/exchange_mailbox_tool/config.py
import os
from pypsrp.wsman import WSMan


# ── Конфигурация (все параметры через env) ─────────────────────
AD_URI = os.getenv("EXCHANGE_AD_URI", "ldaps://rosamund.center-inform.ru")
AD_BASE_DN = os.getenv("EXCHANGE_AD_BASE_DN", "DC=center-inform,DC=ru")
EXCHANGE_HOST = os.getenv("EXCHANGE_HOST", "kitana.center-inform.ru")

# Add-RoleGroupMember "View-Only Organization Management" -Member "svc_ai_assistant"

SVC_USER = os.getenv("EXCHANGE_SVC_USER", "CENTER-INFORM\\svc_ai_assistant")
SVC_PASS = os.getenv("EXCHANGE_SVC_PASS", "AjUDv3Kz180R")  # ОБЯЗАТЕЛЬНО в .env

# ── Пороги ──────────────────────────────────────────────────────
# INLINE_THRESHOLD — до какого размера список отдаём модели целиком
# в JSON, не прикрепляя таблицу. Для одного пользователя (permissions,
# forwarding) обычно 1-5 записей — inline.
INLINE_THRESHOLD = int(os.getenv("INLINE_THRESHOLD", "10"))

# MAX_TABLE_ROWS — safety cap для side-channel-таблиц. Согласован
# с mail_audit_tool и gateway_status_tool (общее значение 200).
# Если записей больше — таблица обрежется, плашка "Показаны N из M"
# и флаг truncated сообщат об этом.
MAX_TABLE_ROWS = int(os.getenv("EXCHANGE_MAX_TABLE_ROWS", "200"))

# ── Подключение: Remote PowerShell вместо локального snap-in ──
# Exchange 2019 предоставляет endpoint "Microsoft.Exchange", в котором
# модуль управления уже загружен. Это избавляет от Add-PSSnapin и
# от необходимости ставить Exchange Management Tools на клиенте.
#
# path="powershell" — endpoint виртуального каталога PowerShell.
# Не "wsman" и не "PowerShell" (регистр не важен, но "powershell"
# проверенно работает с pypsrp).
WSMAN_PATH = os.getenv("EXCHANGE_WSMAN_PATH", "powershell")
WSMAN_CONFIGURATION = os.getenv(
    "EXCHANGE_WSMAN_CONFIGURATION", "Microsoft.Exchange"
)

wsman = WSMan(
    server=EXCHANGE_HOST,
    port=int(os.getenv("EXCHANGE_WSMAN_PORT", "443")),
    path=WSMAN_PATH,
    username=SVC_USER,
    password=SVC_PASS,
    ssl=os.getenv("EXCHANGE_WSMAN_SSL", "true").lower() == "true",
    auth=os.getenv("EXCHANGE_WSMAN_AUTH", "ntlm"),
    cert_validation=False,
    operation_timeout=int(os.getenv("EXCHANGE_WSMAN_TIMEOUT", "180")),
)