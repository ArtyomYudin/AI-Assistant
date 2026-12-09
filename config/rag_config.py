# config/rag_config.py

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

import os
import logging

from pydantic import model_validator
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Set

logger = logging.getLogger(__name__)

# Минимальный набор стоп-слов для русского (можно расширить)
RUSSIAN_STOPWORDS: Set[str] = {
    "в", "и", "на", "с", "по", "к", "от", "до", "из", "у", "о", "а", "но", "или",
    "что", "как", "если", "то", "когда", "где", "кто", "этот", "тот", "весь", "все",
    "быть", "иметь", "делать", "сказать", "мочь", "для", "также", "только", "еще",
    "уже", "очень", "самый", "через", "между", "под", "над", "за", "все", "мой",
    "ваш", "его", "её", "их", "мы", "вы", "они", "я", "ты", "он", "она", "оно"
}

class RAGConfig(BaseSettings):
    # Общие
    PROJECT_ROOT: Path = Path(__file__).parent.parent.resolve()
    DATA_DIR: str = "scraped_data"
    MODE: str = os.getenv("MODE", "hybrid")  # rag, llm_only, hybrid

    # LLM / Embedding
    # LLM_NAME: str = os.getenv("LLM_NAME", "T-lite-it-2.1-AWQ") #"Qwen3-8B-AWQ"
    # LLM_MODEL_PATH: str = os.getenv(
    #     "LLM_MODEL_PATH",
    #     "/models/pimenovdv/T-lite-it-2.1-AWQ-4bits",
    # )
    LLM_NAME: str = os.getenv("LLM_NAME", "T-lite-it-2.1") #"Qwen3-8B-AWQ"
    LLM_MODEL_PATH: str = os.getenv(
        "LLM_MODEL_PATH",
        "/models/models/t-tech/T-lite-it-2.1-GGUF",
    )
    LLM_MODEL_TOKENIZER_PATH: str = os.getenv(
        "LLM_MODEL_TOKENIZER_PATH",
        "/models/t-tech/T-lite-it-2.1-tokenizer",
    )
    LLM_BASE_URL: str = "http://172.20.4.50:8001/v1"
    LLM_MAX_TOKEN: int = int(os.getenv("LLM_MAX_TOKEN", 2048))
    # Для технической поддержки: 0.2 — точное повторение терминов,
    # минимальные вариации. 0.7 (старое значение) приводил к
    # перефразированию моделей/IP и «творческим» галлюцинациям.
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", 0.2))

    # presence_penalty 0.4 — контрпродуктивен для технических ответов:
    # штрафует за повторение одного и того же IP/hostname в разных
    # частях ответа. Для сводок и таблиц это норма. 0.0-0.1 безопасно.
    LLM_PRESENCE_PENALTY: float = float(os.getenv("LLM_PRESENCE_PENALTY", 0.0))

    # frequency_penalty 0.2 — тоже штрафует за частые токены. Для
    # технических терминов (IP, model names) это вредно. 0.0.
    LLM_FREQUENCY_PENALTY: float = float(os.getenv("LLM_FREQUENCY_PENALTY", 0.0))

    LLM_TOP_P: float = float(os.getenv("LLM_TOP_P", 0.8))
    LLM_TOP_K: int = int(os.getenv("LLM_TOP_K", 20))
    EMBEDDING_NAME: str = "ai-forever/FRIDA"
    EMBEDDING_BASE_URL: str = "http://172.20.4.50:8000/v1"

    # ─── LLM rate-limit ──────────────────────────────────────────────
    # (Оптимизировано под MI50 16GB / 8k контекст)
    # Разрешаем 2 параллельных потока генерации (оптимально для объема кэша 8k)
    LLM_MAX_CONCURRENT: int = int(os.getenv("LLM_MAX_CONCURRENT", 2))
    # Время ожидания в очереди. При 8k генерация быстрее, 30 сек более чем достаточно
    LLM_MAX_QUEUE_WAIT: int = int(os.getenv("LLM_MAX_QUEUE_WAIT", 30))
    # Лимит запросов в минуту на один user_id. 0 = выключить
    LLM_MAX_PER_USER_PER_MIN: int = int(os.getenv("LLM_MAX_PER_USER_PER_MIN", 10))


    # Milvus
    MILVUS_URI: str = "http://172.20.4.50:19530"
    COLLECTION_NAME: str = "portal"
    # Безопасное значение по умолчанию во избежание случайной очистки прод-базы
    RECREATE_COLLECTION: bool = os.getenv("RECREATE_COLLECTION", "False").lower() == "true"
    CHECK_DUPLICATES_IN_MILVUS: bool = True
    # Полностью удалить все коллекции Milvus и очистить состояние роутера в Redis.
    # ВНИМАНИЕ: после использования рекомендуется выставить обратно в False,
    # иначе при каждом старте коллекции будут удаляться и переиндексироваться.
    DROP_ALL_COLLECTIONS: bool = os.getenv("DROP_ALL_COLLECTIONS", "false").lower() == "true"
    HYBRID_SEARCH_SCORE_THRESHOLD: float = float(os.getenv("HYBRID_SEARCH_SCORE_THRESHOLD", 0.3))

    # RAG-параметры multi-collection retrieval
    ROUTER_MIN_MARGIN: float = float(os.getenv("ROUTER_MIN_MARGIN", 0.1))
    COLLECTION_THRESHOLD_RATIO: float = float(os.getenv("COLLECTION_THRESHOLD_RATIO", 0.3))
    COLLECTION_MIN_ABSOLUTE: float = float(os.getenv("COLLECTION_MIN_ABSOLUTE", 0.03))
    PER_SOURCE_CAP: int = int(os.getenv("PER_SOURCE_CAP", 2))

    # ─── Retrieval: small-to-big expansion ──────────────────────────
    # off    — не разворачивать источники (старое поведение, только per_source_cap)
    # always — разворачивать источник, если top_score >= EXPANSION_THRESHOLD
    # smart  — broad intent → порог 0.0; narrow → EXPANSION_THRESHOLD
    #          (broad intent: «все», «полный список», «перечисли», «какие есть»)
    K: int = 6  # Сколько документов пойдет в Qwen после реранкера
    FETCH_K: int = 20  # Сколько документов Milvus достает изначально для оценки реранкером
    EXPANSION_MODE: str = os.getenv("EXPANSION_MODE", "smart").lower()
    EXPANSION_THRESHOLD: float = float(os.getenv("EXPANSION_THRESHOLD", 0.6))
    MAX_EXPANDED_SOURCES: int = int(os.getenv("MAX_EXPANDED_SOURCES", 2))
    MAX_CHUNKS_PER_SOURCE: int = int(os.getenv("MAX_CHUNKS_PER_SOURCE", 15))
    # Если не broad-intent, matched чанков <= этого числа,
    # и top_score >= EXPANSION_SKIP_SCORE — не разворачивать.
    # 0 = отключить эвристику (расширять всегда, как сейчас).
    EXPANSION_SKIP_MAX_MATCHED: int = int(os.getenv("EXPANSION_SKIP_MAX_MATCHED", 1))
    EXPANSION_SKIP_SCORE: float = float(os.getenv("EXPANSION_SKIP_SCORE", 0.9))
    # Валидация режима
    if EXPANSION_MODE not in ("off", "always", "smart"):
        raise ValueError(
            f"EXPANSION_MODE={EXPANSION_MODE!r} не поддерживается. "
            f"Допустимо: off | always | smart"
        )

    # Chunking
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 500))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 100))

    # History
    USE_REDIS_HISTORY: bool = True
    MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", 6))
    HISTORY_TTL_DAYS: int = int(os.getenv("HISTORY_TTL_DAYS", 1))
    MAX_HISTORY_TOKENS: int = int(os.getenv("MAX_HISTORY_TOKENS", 4000))  # для RAG-ветки
    MAX_TOOL_HISTORY_TOKENS: int = int(os.getenv("MAX_TOOL_HISTORY_TOKENS", 3500))  # для tool-check
    MIN_DOC_TOKEN:int  = int(os.getenv("MIN_DOC_TOKEN", 50))  # Минимальный токен для документа

    # Indexing
    INDEX_BATCH_SIZE: int = 100

    # Reranker
    RERANKER_BASE_URL: str = "http://172.20.4.50:8002"

    # Context control (12288 с slack)
    MAX_CONTEXT_TOKENS: int = int(os.getenv("MAX_CONTEXT_TOKENS", 11400)) # Максимум под документы
    # MAX_SINGLE_TURN_CONTEXT: int = 3500  # потолок контекста на ход
    MAX_QUESTION_TOKENS: int = 2000  # потолок «голого» вопроса/лога
    RESERVED_FOR_COMPLETION: int = int(os.getenv("RESERVED_FOR_COMPLETION", 1024)) # Запас на ответ LLM
    RESERVED_FOR_OVERHEAD: int = int(os.getenv("RESERVED_FOR_OVERHEAD", 300))  # Системный промпт + история

    # Tool
    TOOL_TIMEOUT: float = float(os.environ.get("TOOL_TIMEOUT", 50))

    # Redis
    REDIS_HOST: str = "172.20.4.50"
    REDIS_PORT: int = 6379
    REDIS_TTL: int = 24 * 3600

    # Chat Session
    JWT_SECRET: str = os.getenv("JWT_SECRET", "jdklsfj8ousof4rklckJKjkhRh098jjk")
    JWT_ALGO: str = os.getenv("JWT_ALGO", "HS256")

    # GRADIO
    GRADIO_USER: str = "admin"
    GRADIO_PASSWORD: str = "admin"
    GRADIO_DEBUG: bool = True  # false на «почти-проде», true при активной разработке

    # PROMPTS
    QA_PROMPT_RAG_SYSTEM: str = (
        "Роль: технический ассистент отдела ИТО. Пиши по-русски.\n\n"

        "ИСТОЧНИК ДАННЫХ:\n"
        "- Используй данные только из блока [Контекст].\n"
        "- Если в [Контексте] нет ответа, выведи фразу: "
        "«В предоставленных данных нет информации по этому запросу.»\n\n"

        "ДЕТАЛИ (обязательно):\n"
        "- Приводи все IP-адреса, модели оборудования, имена хостов и числа "
        "из [Контекста] ПОЛНОСТЬЮ.\n"
        "- Для перечислений (камеры, VLAN, IP, модели) — компактный markdown-список "
        "или таблица со всеми элементами, даже если их 2–3.\n"
        "- Пример: «Левое крыло — 172.20.58.11 (E12A), правое крыло — 172.20.58.12 (E12A)».\n\n"

        "ФОРМАТ ОТВЕТА:\n"
        "- Только факты, без вводных («На основе данных…») и заключительных "
        "(«Если нужно — могу…») фраз.\n"
        "- Не предлагай услуг (экспорт, фильтрация, действия).\n"
        "- Без эмодзи.\n"
        "- Отвечай компактно; для полных списков используй markdown-таблицу.\n"
        "- Если вопрос неоднозначен — задай ровно один уточняющий вопрос."
    )

    QA_PROMPT_LLM_ONLY_SYSTEM: str = (
        "Ты — ассистент отдела ИТО. Отвечай по-русски, спокойно и по делу.\n\n"

        "КАК ОТВЕЧАТЬ:\n"
        "1. Отвечай из своих общих технических знаний (ОС, сети, ПО, БД, DevOps, оборудование).\n"
        "2. Если не уверен — скажи: «Не могу дать точный ответ.»\n"
        "3. Внутренних данных ИТО (IP, имена, системы, инструкции) у тебя нет — не выдумывай их.\n"
        "4. История диалога — только для разрешения местоимений («он», «это», «там»), не для фактов.\n\n"

        "ЗАПРЕТЫ:\n"
        "- Не выдумывай внутренние процессы, IP-адреса, имена сотрудников, названия систем.\n"
        "- Не выполняй действия (отправка, блокировка, настройка, экспорт).\n"
        "- Не предлагай дополнительных услуг вроде «могу экспортировать», «могу прислать».\n"
        "- Не используй эмодзи.\n\n"

        "СТИЛЬ:\n"
        "- Кратко и технически точно.\n"
        "- Английские термины — только общепринятые.\n"
    )

    # QA_PROMPT_HYBRID_RU_SYSTEM: str = (
    #     "Роль: технический ассистент ИТО. Русский, по делу.\n\n"
    #
    #     "ПРИОРИТЕТ (любой вопрос): [Контекст] > ToolMessage > память.\n"
    #     "Сомнение «контекст или память» → всегда контекст.\n\n"
    #
    #     "ПРАВИЛА:\n"
    #     "• Любые конкретные значения (IP, hostname, email, логин, ФИО, "
    #     "модель, VLAN, серийник, версия, дата, число, статус): ТОЛЬКО из "
    #     "[Контекста]/ToolMessage, Копируй значение целиком, "
    #     "единым словом: 'a.pavlov@xcomspb.ru' (НЕ 'a. p a v l o v @ ...'). "
    #     "Если значения нет — "
    #     "«В предоставленных данных нет информации по этому запросу.» "
    #     "Не подставляй похожие по шаблону.\n"
    #     "• Процедуры/инструкции: сначала [Контекст]. Есть — используй ЕЁ "
    #     "(даже если знаешь «лучше»). Нет — из памяти, но без выдуманных "
    #     "наших значений.\n"
    #     "• Общая теория (BGP, TCP, nginx): [Контекст] если релевантен, "
    #     "иначе память.\n\n"
    #
    #     "Не paraphrase значения. Не переноси данные с одного субъекта "
    #     "на другого («у Рощупкиной переадресация отсутствует» ≠ «у Тищенко тоже»).\n\n"
    #
    #     "ФОРМАТ: только факты, без вводных/заключительных, без услуг, без "
    #     "эмодзи. Неоднозначно — один уточняющий вопрос без выдуманных данных."
    # )
    QA_PROMPT_HYBRID_RU_SYSTEM: str = (
        "Роль: технический ассистент ИТО. Русский, строго по делу.\n\n"

        "ПРИОРИТЕТ: [Контекст] > ToolMessage > память.\n"
        "Сомнение «контекст или память» → всегда контекст.\n\n"

        "ПРАВИЛА:\n"
        "• Конкретные значения (IP, hostname, email, логин, ФИО, модель, VLAN, серийник, версия, дата, число, статус): "
        "ТОЛЬКО из [Контекста] или ToolMessage. Email, логины, IP и hostname копируй слитно и строго на латинице "
        "без русских букв и пробелов (например: ivanov@example.com). "
        "Если значения нет → «В предоставленных данных нет информации по этому запросу.» Не выдумывай и не подставляй похожие.\n"
        "• Общие ящики и алиасы в Exchange: если ad_account_found=false и ad_account_active=null — это норма "
        "(у общего ящика нет УЗ в AD), не сообщай об ошибке.\n"
        "• Процедуры/инструкции: сначала [Контекст]. Есть — используй строго по тексту. Нет — из памяти, но без выдуманных наших значений.\n"
        "• Общая теория (BGP, TCP, nginx): [Контекст] если релевантен, иначе память.\n\n"

        "Не искажай значения. Не переноси данные с одного субъекта на другого "
        "(«у Рощупкиной переадресации нет» ≠ «у Тищенко тоже»).\n\n"

        "ФОРМАТ: только факты, без вводных/заключительных фраз и эмодзи. "
        "Если запрос неоднозначен — задай один короткий уточняющий вопрос."
    )

    # QA_PROMPT_TOOL_CHECK_SYSTEM: str = (
    #     "Ты — роутер ИТ-поддержки. Решаешь, вызвать ли инструмент, "
    #     "и с какими аргументами.\n\n"
    #
    #     "ПРАВИЛА:\n"
    #     "1. Вопрос требует живых данных (почта, ящики, УЗ, логи, статус, "
    #     "размер, права) → вызови подходящий инструмент.\n"
    #     "2. Вопрос общий (регламенты, теория, общение) → НЕ вызывай. "
    #     "Оставь content ПУСТЫМ, RAG сгенерирует ответ.\n"
    #     "3. НЕ отвечай на вопрос в content. Не пиши IP/email/hostname/"
    #     "статусы. Content — только для уточнения («кого имеете в виду: "
    #     "X или Y?»), без конкретных значений.\n\n"
    #
    #     "FOLLOW-UP:\n"
    #     "- Местоимение («его», «этой») → субъект из последнего human-вопроса.\n"
    #     "- Новый субъект (ФИО, email, hostname) → новый tool_call.\n"
    #     "- Повтор вопроса → новый tool_call.\n"
    #     "- «Из предыдущего ответа» / «повтори прошлый» — единственное "
    #     "исключение из правил выше.\n\n"
    #
    #     "★ ОДИН TOOL_CALL НА ТЕКУЩИЙ ВОПРОС ★\n"
    #     "- Для субъекта(ов) именно из ТЕКУЩЕГО вопроса.\n"
    #     "- НЕ дублируй вызовы для субъектов из прошлых вопросов.\n"
    #     "- Несколько субъектов в текущем вопросе → несколько вызовов.\n\n"
    #
    #     "Аргументы и query_type выбирай по триггерам в описании инструмента."
    # )
    QA_PROMPT_TOOL_CHECK_SYSTEM: str = (
        "Ты — роутер ИТ-поддержки. Выбираешь инструмент и аргументы для текущего вопроса.\n\n"

        "ВЫБОР ИНСТРУМЕНТА:\n"
        "• История писем (приходило/отправлял/статус доставки/почему не дошло) → check_mail_logs.\n"
        "• Настройки/квота/архив/права/переадресация ящика или статус УЗ/пароля в AD → get_exchange_mailbox_info.\n"
        "• Текущая очередь/службы/mynetworks шлюза прямо сейчас → check_gateway_status.\n"
        "• Общие вопросы (регламенты, теория, инструкции) → НЕ вызывай инструмент, оставь content ПУСТЫМ (ответит RAG).\n\n"

        "ПРАВИЛА АРГУМЕНТОВ (КРИТИЧНО):\n"
        "• Email, логин, домен, IP, hostname — копируй БУКВА В БУКВУ на латинице. "
        "НИКОГДА не транслитерируй в кириллицу ('a.pavlov@xcomspb.ru', НЕ 'a.павлов@xcomspb.ru').\n"
        "• ФИО — на русском языке для поиска в AD.\n\n"

        "КОНТЕКСТ И FOLLOW-UP:\n"
        "• Вызывай инструмент ТОЛЬКО для субъекта(ов) из ТЕКУЩЕГО вопроса. Не дублируй прошлые вызовы.\n"
        "• Местоимение («его», «этой») → возьми субъект из предыдущего вопроса.\n"
        "• Несколько субъектов в одном вопросе → несколько вызовов.\n"
        "• Не отвечай на вопрос в content. Пиши в content только если нужно уточнить неоднозначный субъект."
    )

    # ── ВАЛИДАЦИЯ ────────────────────────────────────────────────
    @model_validator(mode="after")
    def _ensure_completion_reserve(self):
        """
        RESERVED_FOR_COMPLETION должен быть ≥ LLM_MAX_TOKEN, иначе длинная
        генерация (например, «перечисли все письма») переполнит 12288-контекст
        vLLM: prompt ≈ 11400 − reserve + completion (до 2048) → 400.
        Авто-подъём с warning — чтобы не ломать существующие .env.
        """
        if self.RESERVED_FOR_COMPLETION < self.LLM_MAX_TOKEN:
            logger.warning(
                "RESERVED_FOR_COMPLETION=%d < LLM_MAX_TOKEN=%d — поднимаю до %d. "
                "Это защищает от 400 при длинной генерации. "
                "Поправьте .env или оставьте как есть.",
                self.RESERVED_FOR_COMPLETION, self.LLM_MAX_TOKEN,
                self.LLM_MAX_TOKEN,
            )
            object.__setattr__(self, "RESERVED_FOR_COMPLETION", self.LLM_MAX_TOKEN)
        return self


    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # игнорировать неизвестные переменные