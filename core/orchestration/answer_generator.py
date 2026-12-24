# core/orchestration/answer_generator.py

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

import asyncio
import json
import logging
import re
import time
from typing import AsyncIterator, Awaitable, Callable, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage,
)

from config.rag_config import RAGConfig
from core.storage.chat_history import RedisChatHistory
from core.models.model_provider import ModelProvider
from core.common.polite_detector import PoliteDetector
from core.orchestration.prompt_builder import PromptBuilder
from core.orchestration.prompt_diagnostics import log_full_messages, log_prompt_stats
from core.models.rate_limiter import LLMRateLimiter, RateLimitExceeded
from core.tools.context import run_tool_calls_with_attachments
from core.tools.executor import ToolExecutor
from core.common.text import count_tokens, count_msg_tokens, truncate_text_by_tokens
from core.tools.hints import format_tool_hint
from core.tools.shared.email_sanitizer import sanitize_mail_arg

logger = logging.getLogger(__name__)

Retriever = Callable[[str, Optional[str]], Awaitable[List[Document]]]
HistoryFactory = Callable[[str], RedisChatHistory]

_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

class AnswerGenerator:
    """
    Стримит ответ пользователю.

    Диспетчеризация:
      1) пустой вопрос / вежливая фраза → мгновенный ответ
      2) параллельно: retrieval + история
      3) tool-check
      4) три исхода tool-check:
            A) tool_calls → tool-flow (tool + RAG-контекст параллельно)
            B) content-уточнение ('?' + <300) → прямой ответ, retrieval отменяется
            C) иначе → rag-flow (без «черновика»)
    """

    def __init__(
        self,
        *,
        config: RAGConfig,
        retriever: Retriever,
        history_factory: HistoryFactory,
        models: ModelProvider,
        prompts: PromptBuilder,
        tool_executor: ToolExecutor,
        limiter: LLMRateLimiter,
    ):
        self.config = config
        self.retriever = retriever
        self.history_factory = history_factory
        self.models = models
        self.prompts = prompts
        self.tool_executor = tool_executor
        self.llm_limiter = limiter

    # ── Публичная точка входа ────────────────────────────────────

    async def stream(self, question: str, user_id: str = "default") -> AsyncIterator[dict]:
        start_time = time.time()
        logger.debug(f"[{user_id}] 🚀 Начал обработку: {question[:100]}...")

        if not question.strip():
            yield {"type": "response", "text": "Пожалуйста, задайте вопрос."}
            return

        if PoliteDetector.is_polite(question):
            yield {"type": "response", "text": PoliteDetector.reply(question)}
            return

        # обрезаем для LLM сразу на входе. Retrieval получает
        # оригинал — ему важна полная семантика. Всё, что идёт в LLM
        # (tool-check, tool-flow, rag-flow), использует обрезанную версию.
        question_for_llm = truncate_text_by_tokens(
            question, self.config.MAX_QUESTION_TOKENS
        )
        if len(question_for_llm) < len(question):
            logger.warning(
                "[%s] Question обрезан для LLM: %d → %d символов",
                user_id, len(question), len(question_for_llm),
            )

        yield {"type": "status", "text": "🔍 Ищу информацию...\n"}

        # Параллельный старт: retrieval + история
        retrieval_task = asyncio.create_task(self.retriever(question, user_id))
        history_task = asyncio.create_task(
            asyncio.to_thread(self.history_factory(user_id).get_messages)
        )

        try:
            hist = await history_task
            logger.debug(f"[{user_id}] ✅ История: {len(hist)} сообщений")
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка истории: {e}")
            hist = []

        # Tool-check
        # передаём обрезанный question дальше
        first_response, tool_messages = await self._tool_check(
            question_for_llm, hist, user_id
        )

        # if first_response and getattr(first_response, "tool_calls", None):
        #     async for chunk in self._tool_flow(
        #         question, user_id, hist, tool_messages, first_response,
        #         retrieval_task, start_time,
        #     ):
        #         yield chunk
        # else:
        #     # tool-check мог сгенерировать текст, но без tool_calls —
        #     # в этом случае передаём его в RAG как «черновик структуры».
        #     # Роутер не должен давать фактический ответ (system prompt
        #     # это запрещает), но если дал — используем только для понимания
        #     # структуры, не как источник значений (см. _rag_flow).
        #     preanswer = ""
        #     if first_response and getattr(first_response, "content", None):
        #         preanswer = first_response.content.strip()
        #     async for chunk in self._rag_flow(
        #         question, user_id, hist, retrieval_task, start_time, preliminary_answer=preanswer,
        #     ):
        #         yield chunk

        # ── Ветка A: tool_calls → tool_flow (гибрид: tool + RAG) ────
        if first_response and getattr(first_response, "tool_calls", None):
            async for chunk in self._tool_flow(
                    question, user_id, hist, tool_messages, first_response,
                    retrieval_task, start_time,
            ):
                yield chunk
            return

        # ── Ветка B: уточнение (content c '?' и короткий) ───────────
        content = (first_response.content or "").strip() if first_response else ""
        if content and content.endswith("?") and len(content) < 300:
            logger.info(
                "[%s] tool-check вернул уточнение: %r",
                user_id, content[:80],
            )
            if not retrieval_task.done():
                retrieval_task.cancel()
            yield {"type": "response", "text": content}
            return

        # ── Ветка C: content есть, но это не уточнение (отказ/шум) ──
        if content:
            logger.warning(
                "[%s] tool-check вернул content без tool_calls и без '?': %r. "
                "Отброшен, идём в RAG (см. QA_PROMPT_TOOL_CHECK_SYSTEM).",
                user_id, content[:80],
            )

        # ── Ветка C (продолжение): обычный RAG-путь ─────────────────
        async for chunk in self._rag_flow(
                question, user_id, hist, retrieval_task, start_time,
        ):
            yield chunk

    # ── Tool-check ───────────────────────────────────────────────

    # async def _tool_check(
    #     self,
    #     question: str,
    #     hist: List[BaseMessage],
    #     user_id: str,
    # ) -> tuple[Optional[BaseMessage], List[BaseMessage]]:
    #     truncated_tool_hist = self.prompts.truncate_history_safe(
    #         hist, self.config.MAX_TOOL_HISTORY_TOKENS
    #     )
    #     # Используем единый счётчик с tool_calls — иначе AIMessage с
    #     # tool_calls занижает бюджет и попадает в LLM с переполнением.
    #     tool_hist_tokens = sum(
    #         count_msg_tokens(m, include_role=True) for m in truncated_tool_hist
    #     )
    #     logger.debug(
    #         f"[{user_id}] 🧠 Tool-check история сжата: {len(truncated_tool_hist)}/"
    #         f"{len(hist)} сообщений ({tool_hist_tokens} токенов)"
    #     )
    #
    #     tool_messages: List[BaseMessage] = [
    #         SystemMessage(content=self.config.QA_PROMPT_TOOL_CHECK_SYSTEM),
    #         *truncated_tool_hist,
    #         HumanMessage(content=question),
    #     ]
    #
    #     try:
    #         first_response = await self.models.tool_check_llm.ainvoke(tool_messages)
    #         return first_response, tool_messages
    #     except Exception as e:
    #         logger.exception(f"[{user_id}] ❌ Ошибка tool-check: {e}")
    #         return None, tool_messages


    @staticmethod
    def _strip_image_urls(text: str) -> str:
        """Заменяет ![alt](url) на [alt]/[скриншот] — для истории LLM."""

        def _repl(m: re.Match) -> str:
            alt = (m.group(1) or "").strip()
            # Docling кладёт "Image" — бесполезный alt
            if alt and alt.lower() not in ("image", "img"):
                return f"[{alt}]"
            return "[скриншот]"

        return _IMG_RE.sub(_repl, text)


    async def _tool_check(
            self,
            question: str,
            hist: List[BaseMessage],
            user_id: str,
    ) -> tuple[Optional[BaseMessage], List[BaseMessage]]:
        # Hint из отдельного хранилища (см. _tool_flow, где он пишется).
        # НЕ из messages[] — это позволяет не ломать RAG-контекст.
        try:
            last_tool_call_hint = self.history_factory(user_id).get_last_tool_hint()
        except Exception as e:
            logger.warning("[%s] hint unavailable: %s", user_id, e)
            last_tool_call_hint = None

        tool_messages: List[BaseMessage] = [
            SystemMessage(content=self.config.QA_PROMPT_TOOL_CHECK_SYSTEM),
        ]

        if last_tool_call_hint:
            tool_messages.append(SystemMessage(content=(
                f"Предыдущий успешный tool_call (контекст темы, НЕ данные):\n"
                f"  {last_tool_call_hint}\n\n"
                "Если ТЕКУЩИЙ вопрос — продолжение той же темы (другой субъект, "
                "другой период, другой статус) — вызови ТОТ ЖЕ инструмент, "
                "пересмотрев параметры под текущий вопрос.\n"
                "НЕ копируй значения из hint — они относятся к прошлому субъекту. "
                "Для нового субъекта возьми ФИО/email из текущего вопроса."
            )))

        tool_messages.append(HumanMessage(content=question))

        tool_hist_tokens = sum(
            count_msg_tokens(m, include_role=True) for m in tool_messages
        )
        logger.debug(
            f"[{user_id}] 🧠 Tool-check: hint+topic "
            f"({tool_hist_tokens} tok, hint={bool(last_tool_call_hint)})"
        )

        try:
            first_response = await self.models.tool_check_llm.ainvoke(tool_messages)
            return first_response, tool_messages
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка tool-check: {e}")
            return None, tool_messages

    # ── Ветка A: tool-flow ──────────────────────────────────────

    async def _tool_flow(
        self,
        question: str,
        user_id: str,
        hist: List[BaseMessage],
        tool_messages: List[BaseMessage],
        first_response: BaseMessage,
        retrieval_task: "asyncio.Task[List[Document]]",
        start_time: float,
    ) -> AsyncIterator[dict]:
        # Дожидаемся retrieval (он уже стартовал параллельно)
        retrieval_docs: List[Document] = []
        try:
            retrieval_docs = await asyncio.wait_for(retrieval_task, timeout=5.0)
            logger.info(
                "[%s] tool-flow: retrieval вернул %d docs (для RAG-контекста)",
                user_id, len(retrieval_docs),
            )
        except asyncio.TimeoutError:
            logger.warning(
                "[%s] tool-flow: retrieval не успел за 5с — работаю без RAG",
                user_id,
            )
            if not retrieval_task.done():
                retrieval_task.cancel()
        except Exception as e:
            logger.warning(
                "[%s] tool-flow: retrieval ошибка (%s) — работаю без RAG",
                user_id, e,
            )

        yield {"type": "status", "text": "🛠️ Выполняю внешний запрос...\n"}

        if first_response.tool_calls and first_response.content:
            logger.debug(
                "[%s] tool-flow: отбрасываю content роутера (%d chars) — служебный разбор",
                user_id, len(first_response.content),
            )
            first_response = AIMessage(
                content="",
                tool_calls=first_response.tool_calls,
            )
        tool_messages.append(first_response)
        # tool_messages.append(first_response)

        # ── Санитизация args для инструментов с email-аргументами ──
        # Модель 8B иногда транслитерирует ('a.павлов@' вместо 'a.pavlov@'),
        # вставляет пробелы ('s. yudin@') или подменяет редкую фамилию на
        # частотную ('pavlov' → 'ivanov'). Санитайзер берёт канонический email
        # из user_query, если он там есть.

        _EMAIL_TOOLS = {"check_mail_logs"}  # расширять при добавлении новых

        for tc in first_response.tool_calls:
            if tc["name"] not in _EMAIL_TOOLS:
                continue
            args = dict(tc.get("args") or {})
            for key in ("sender", "recipient"):
                if args.get(key):
                    original = args[key]
                    cleaned = sanitize_mail_arg(original, user_query=question)
                    if cleaned and cleaned != original:
                        logger.warning(
                            "[%s] tool_call %s.%s: %r -> %r (sanitized)",
                            user_id, tc["name"], key, original, cleaned,
                        )
                        args[key] = cleaned
            # Передаём user_query в сам инструмент (для _resolve_mail_filter)
            args["user_query"] = question
            tc["args"] = args

        # Хелпер инкапсулирует set_current_tool_call_id + exec + pop
        # внутри одной таски. ContextVar изолирован по asyncio-таске,
        # поэтому pop должен происходить там же, где set — иначе
        # attachments теряются (см. core/tools/context.py).
        results, attached_markdown = await run_tool_calls_with_attachments(
            first_response.tool_calls,
            self.tool_executor.exec_tool,
        )

        for tc, result in zip(first_response.tool_calls, results):
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=tc["id"],
                )
            )

        if attached_markdown:
            logger.info(
                "[%s] tool-flow: attachments collected (%d chars)",
                user_id, len(attached_markdown),
            )

        # Сохраняем hint последнего tool_call для следующего turn'а.
        # Делаем это ДО стриминга ответа: даже если LLM упадёт, следующий
        # вопрос должен знать «о чём был прошлый запрос» (hint — это про
        # tool_call, а не про ответ).
        if first_response.tool_calls:
            try:
                tc0 = first_response.tool_calls[0]
                hint = format_tool_hint(tc0["name"], tc0.get("args") or {})
                self.history_factory(user_id).set_last_tool_hint(hint)
                logger.debug("[%s] tool-flow: hint saved: %s", user_id, hint)
            except Exception as e:
                logger.warning("[%s] tool-flow: save hint failed: %s", user_id, e)

        yield {"type": "status", "text": "🧠 Формирую ответ...\n"}

        # Заменяем system-промпт роутера на боевой QA-промпт
        tool_messages[0] = SystemMessage(
            content=self.prompts.get_system_prompt(self.config.MODE)
        )

        # Добавляем RAG-контекст, если retrieval что-то нашёл

        # считаем уже занятый бюджет ДО вставки RAG-контекста ──
        # tool_messages на этой строке содержит:
        #   QA-system + truncated_tool_hist + Human(question)
        #   + AIMessage(tool_calls) + ToolMessage(JSON result)
        already_used_tokens = sum(
            count_msg_tokens(m, include_role=True) for m in tool_messages
        )
        rag_budget = (
                self.config.MAX_CONTEXT_TOKENS
                - already_used_tokens
                - self.config.RESERVED_FOR_COMPLETION
        )
        logger.info(
            "[%s] tool-flow budget: already_used=%d tok, rag_budget=%d tok "
            "(max_context=%d, completion_reserve=%d)",
            user_id, already_used_tokens, rag_budget,
            self.config.MAX_CONTEXT_TOKENS, self.config.RESERVED_FOR_COMPLETION,
        )
        log_prompt_stats(user_id, tool_messages, branch="tool-flow/pre-rag")

        if retrieval_docs and rag_budget > self.config.MIN_DOC_TOKEN:
            try:
                rag_context, _, _ = self.prompts.build_context(
                    retrieval_docs, hist, question,
                    available_override=rag_budget,
                )
                if rag_context.strip():
                    # tool_messages.insert(
                    #     1,
                    #     SystemMessage(content=(
                    #         "Дополнительный контекст из внутренних документов "
                    #         "(относится к части вопроса про инфраструктуру):\n"
                    #         f"{rag_context}"
                    #     )),
                    # )
                    tool_messages.append(SystemMessage(content=(
                        "Контекст из внутренних документов для ответа на часть вопроса, "
                        "НЕ покрытую инструментами:\n"
                        f"{rag_context}\n\n"
                        "★ Ответь на ВСЕ части вопроса: и ту, что покрыта ToolMessage, "
                        "и ту, что относится к этому контексту. "
                        "Значения из контекста (IP, модели, расположения) приводи полностью."
                    )))
                    logger.info(
                        "[%s] tool-flow: RAG-контекст добавлен (%d chars, ~%d tok)",
                        user_id, len(rag_context), count_tokens(rag_context),
                    )
                else:
                    logger.info(
                        "[%s] tool-flow: RAG-контекст пуст (build_context вернул '')",
                        user_id,
                    )
            except Exception as e:
                logger.warning(
                    "[%s] tool-flow: не удалось построить RAG-контекст: %s",
                    user_id, e,
                )
        elif retrieval_docs:
            # Бюджета нет — вставка RAG-контекста гарантированно приведёт к 400.
            logger.warning(
                "[%s] tool-flow: ⚠️ RAG-контекст пропущен — rag_budget=%d tok "
                "≤ MIN_DOC_TOKEN=%d. already_used=%d + completion=%d > "
                "MAX_CONTEXT_TOKENS=%d",
                user_id, rag_budget, self.config.MIN_DOC_TOKEN,
                already_used_tokens, self.config.RESERVED_FOR_COMPLETION,
                self.config.MAX_CONTEXT_TOKENS,
            )

        log_prompt_stats(user_id, tool_messages, branch="tool-flow")
        log_full_messages(user_id, tool_messages, branch="tool-flow")
        self.tool_executor.validate_tool_calls(tool_messages, user_id)

        attachments = []
        seen_urls = set()
        for d in retrieval_docs:
            for url in d.metadata.get("image_urls", []) or []:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                attachments.append({
                    "url": url,
                    "title": d.metadata.get("title", ""),
                    "source": d.metadata.get("source", ""),
                })

        llm_start = time.time()
        full = ""
        buffer = ""
        ttft_seconds = 0.0
        first_token_received = False

        if not self.llm_limiter.is_available():
            yield {"type": "status", "text": "⏳ Ожидаю свободный слот LLM...\n"}

        try:
            async with self.llm_limiter.acquire(user_id=user_id):
                async for chunk in self.models.llm.astream(tool_messages):
                    content = chunk.content
                    if content:
                        if not first_token_received:
                            ttft_seconds = time.time() - llm_start
                            first_token_received = True
                            logger.debug(
                                f"[{user_id}] ⚡ [tool-flow] Первый токен за {ttft_seconds:.2f}с"
                            )
                        full += content
                        buffer += content
                        if len(buffer) > 50 or content in ".!?\n":
                            yield {"type": "response", "text": buffer}
                            buffer = ""
            if buffer:
                yield {"type": "response", "text": buffer}

            # Сохраняем чистый ответ модели ДО прикрепления таблиц
            llm_only_reply = full

            # ── прикрепляем таблицы, собранные из тасок ДО стриминга ──
            # attached_markdown получен в _run_with_tc_context (см. выше),
            # pop_attachments_for_calls здесь не нужен.
            if attached_markdown:
                suffix = f"\n\n{attached_markdown}"
                full += suffix
                yield {"type": "response", "text": suffix}

        except RateLimitExceeded as e:
            if attached_markdown:
                yield {"type": "response", "text": attached_markdown}
            logger.warning(f"[{user_id}] Rate limit (tool-flow): {e}")
            yield {"type": "error", "text": str(e)}
            return
        except Exception as e:
            if attached_markdown:
                yield {"type": "response", "text": attached_markdown}
            logger.exception(f"[{user_id}] ❌ Генерация (tool-flow): {e}")
            yield {"type": "error", "text": "Произошла ошибка при генерации ответа."}
            return

        if attachments:
            # Уже в ответе (LLM сохранил ![](...) в тексте)? — не дублируем.
            missing = [a for a in attachments if a.get("url") and a["url"] not in full]
            if missing:
                yield {"type": "attachments", "items": missing}
            else:
                logger.debug(
                    "[%s] attachments: все %d URL уже в ответе — fallback не нужен",
                    user_id, len(attachments),
                )

        if llm_only_reply.strip():
            # generated_tokens — ТОЛЬКО то, что выдала LLM.
            # attached_markdown (side-channel-таблица) генерится на сервере,
            # в decode_tok/s она не входит — иначе метрика завышается в
            # десятки раз (200-row таблица = ~10000 tok, а LLM-ответ = ~120 tok).
            generated_tokens = count_tokens(llm_only_reply)
            attachment_tokens = (
                count_tokens(attached_markdown) if attached_markdown else 0
            )
            total_time = time.time() - start_time
            gen_time = time.time() - llm_start
            decode_time = max(gen_time - ttft_seconds, 0.001)
            decode_tps = generated_tokens / decode_time

            logger.info(
                f"[{user_id}] 📊 TOOL-FLOW: {generated_tokens} tok "
                f"(+{attachment_tokens} tok attach) | "
                f"tools={[tc['name'] for tc in first_response.tool_calls]} | "
                f"TTFT={ttft_seconds:.2f}s | decode={decode_time:.2f}s | "
                f"decode_tok/s={decode_tps:.0f} | tool-flow={total_time:.2f}s"
            )

            # try:
            #     h = self.history_factory(user_id)
            #     h.add_message(HumanMessage(content=question))
            #     h.add_message(first_response)
            #     for tc, result in zip(first_response.tool_calls, results):
            #         h.add_message(ToolMessage(
            #             content=json.dumps(result, ensure_ascii=False),
            #             tool_call_id=tc["id"],
            #         ))
            #     h.add_message(AIMessage(content=full))
            # except Exception as e:
            #     logger.exception(f"[{user_id}] ❌ Ошибка сохранения: {e}")
            try:
                h = self.history_factory(user_id)
                h.add_message(HumanMessage(content=question))
                # Не сохраняем ToolMessage в историю: полный JSON (до 2000 токенов)
                # устаревает, дублирует AI-ответ и раздувает контекст.
                # Если пользователь задаст follow-up — модель вызовет инструмент
                # снова (0.5–1.7с), это дешевле, чем хранить 2000 токенов stale JSON.
                # h.add_message(AIMessage(content=llm_only_reply))
                h.add_message(AIMessage(content=self._strip_image_urls(llm_only_reply)))
            except Exception as e:
                logger.exception(f"[{user_id}] ❌ Ошибка сохранения: {e}")

        logger.debug(f"[{user_id}] 🎯 Tool-flow: {time.time() - start_time:.2f}с")

    # ── Ветка B: RAG-flow ───────────────────────────────────────

    async def _rag_flow(
        self,
        question: str,
        user_id: str,
        hist: List[BaseMessage],
        retrieval_task: "asyncio.Task[List[Document]]",
        start_time: float,
        # preliminary_answer: str = "",
    ) -> AsyncIterator[dict]:
        yield {"type": "status", "text": "📚 Ищу документы...\n"}

        try:
            docs = await retrieval_task
            logger.debug(f"[{user_id}] ✅ Найдено {len(docs)} документов")
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка поиска: {e}")
            yield {"type": "error", "text": "Ошибка при поиске документов."}
            return

        # Follow-up retry: пустой retrieval + есть история
        if not docs and hist:
            last_human = next(
                (m.content for m in reversed(hist) if m.type == "human"),
                None,
            )
            if last_human and last_human.strip() != question.strip():
                combined = f"{last_human} {question}"
                logger.info(
                    f"[{user_id}] 🔁 follow-up retry: "
                    f"'{last_human[:50]}…' + '{question[:50]}…'"
                )
                try:
                    docs = await self.retriever(combined, user_id)
                    logger.info(
                        f"[{user_id}] 🔁 follow-up retry → docs={len(docs)}"
                    )
                except Exception as e:
                    logger.warning(
                        f"[{user_id}] follow-up retry failed: {e}"
                    )

        if not docs:
            if self.config.MODE == "rag":
                yield {"type": "info", "text": "Информация не найдена."}
                return
            logger.info(f"[{user_id}] Нет документов — режим {self.config.MODE}")
            docs = []

        yield {"type": "status", "text": "✅ Документы найдены. Формирую ответ...\n"}

        try:
            context, truncated_history, history_summary = self.prompts.build_context(
                docs, hist, question
            )
            logger.info(
                f"[{user_id}] retrieval: docs={len(docs)}, "
                f"context_chars={len(context)}, "
                f"history_msgs={len(truncated_history)}, "
                f"has_summary={bool(history_summary)}, "
                f"sources={[d.metadata.get('source') for d in docs]}"
            )
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка контекста: {e}")
            yield {"type": "error", "text": "Ошибка при подготовке контекста."}
            return

        if not context and self.config.MODE == "rag":
            yield {"type": "error", "text": "Информация не найдена."}
            return

        logger.info(f"[{user_id}] ПОЛНЫЙ КОНТЕКСТ В LLM:\n{context}")

        messages = self.prompts.build_messages(
            mode=self.config.MODE,
            question=question,
            context=context,
            truncated_history=truncated_history,
            history_summary=history_summary,
        )

        # Собрать attachments (скриншоты) из retrieval-документов
        attachments = []
        seen_urls = set()
        for d in docs:
            for url in d.metadata.get("image_urls", []) or []:
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                attachments.append({
                    "url": url,
                    "title": d.metadata.get("title", ""),
                    "source": d.metadata.get("source", ""),
                })

        # Если tool-check сгенерировал осмысленный ответ, но без tool_calls —
        # используем его как «черновик», на который опирается основная LLM.

        # if preliminary_answer and len(preliminary_answer) >= 30:
        #     # ВАЖНО: это НЕ «факты». Роутер не проверял данные инструментом
        #     # и не смотрел в [Контекст]. Это свободный текст 8B-модели,
        #     # который может содержать выдуманные IP/hostname/модели.
        #     # Использовать как черновик только для структуры/переформулировки,
        #     # не как источник конкретных значений.
        #     messages.insert(-1, SystemMessage(content=(
        #         "Черновик от роутера (НЕ факты, НЕ проверено):\n"
        #         f"{preliminary_answer}\n\n"
        #         "Используй только для понимания структуры ответа. IP/hostname/"
        #         "модели/числа бери ТОЛЬКО из [Контекста] или ToolMessage. "
        #         "Противоречие — прав [Контекст]."
        #     )))
        #     logger.info(
        #         "[%s] rag-flow: preliminary_answer добавлен (%d chars)",
        #         user_id, len(preliminary_answer),
        #     )


        # _has_context = bool(context and context.strip())
        # _allow_preliminary = _has_context or self.config.MODE == "llm_only"
        #
        # if preliminary_answer and len(preliminary_answer) >= 30:
        #     if not _allow_preliminary:
        #         logger.warning(
        #             "[%s] rag-flow: preliminary отброшен — retrieval пуст, "
        #             "tool_call роутер не сделал. Вероятная галлюцинация по аналогии.",
        #             user_id,
        #         )
        #     else:
        #         messages.insert(-1, SystemMessage(content=(
        #             "Черновик от роутера (НЕ факты):\n"
        #             f"{preliminary_answer}\n\n"
        #             "Используй для структуры. Значения — только из [Контекста]/ToolMessage."
        #         )))

        log_prompt_stats(user_id, messages, branch="RAG")
        log_full_messages(user_id, messages, branch="RAG")

        llm_start = time.time()
        full = ""
        buffer = ""
        ttft_seconds = 0.0
        first_token_received = False

        if not self.llm_limiter.is_available():
            yield {"type": "status", "text": "⏳ Ожидаю свободный слот LLM...\n"}

        try:
            async with self.llm_limiter.acquire(user_id=user_id):
                async for chunk in self.models.llm.astream(messages):
                    if content := chunk.content:
                        if not first_token_received:
                            ttft_seconds = time.time() - llm_start
                            first_token_received = True
                            logger.debug(
                                f"[{user_id}] ⚡ Первый токен за {ttft_seconds:.2f}с"
                            )
                            yield {"type": "status", "text": "🧠 Генерирую ответ...\n"}
                        full += content
                        buffer += content
                        if len(buffer) > 50 or content in ".!?\n":
                            yield {"type": "response", "text": buffer}
                            buffer = ""
            if buffer:
                yield {"type": "response", "text": buffer}
        except RateLimitExceeded as e:
            logger.warning(f"[{user_id}] Rate limit: {e}")
            yield {"type": "error", "text": str(e)}
            return
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка генерации: {e}")
            yield {"type": "error", "text": "Произошла ошибка при генерации ответа."}
            return

        if full.strip():
            generated_tokens = count_tokens(full)
            total_time = time.time() - start_time
            gen_time = time.time() - llm_start
            decode_time = max(gen_time - ttft_seconds, 0.001)
            decode_tps = generated_tokens / decode_time
            total_tps = generated_tokens / gen_time

            logger.info(
                f"[{user_id}] 📊 RAG-FLOW: {generated_tokens} tok | "
                f"TTFT={ttft_seconds:.2f}s | decode={decode_time:.2f}s | "
                f"decode_tok/s={decode_tps:.0f} | total_tok/s={total_tps:.0f} | "
                f"RAG-flow={total_time:.2f}s | chars={len(full)}"
            )

            try:
                h = self.history_factory(user_id)
                h.add_message(HumanMessage(content=question))
                # h.add_message(AIMessage(content=full))
                h.add_message(AIMessage(content=self._strip_image_urls(full)))
            except Exception as e:
                logger.exception(f"[{user_id}] ❌ Ошибка сохранения: {e}")

        if attachments:
            # Уже в ответе (LLM сохранил ![](...) в тексте)? — не дублируем.
            missing = [a for a in attachments if a.get("url") and a["url"] not in full]
            if missing:
                yield {"type": "attachments", "items": missing}
            else:
                logger.debug(
                    "[%s] attachments: все %d URL уже в ответе — fallback не нужен",
                    user_id, len(attachments),
                )

        logger.debug(f"[{user_id}] 🎯 RAG-flow: {time.time() - start_time:.2f}с")