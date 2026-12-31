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
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional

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
from core.orchestration.image_placeholders import ImagePlaceholderEngine
from core.models.rate_limiter import LLMRateLimiter, RateLimitExceeded
from core.tools.context import run_tool_calls_with_attachments
from core.tools.executor import ToolExecutor
from core.common.text import AnswerEmailFormatter, count_tokens, count_msg_tokens, truncate_text_by_tokens
from core.tools.hints import format_tool_hint
from core.tools.shared.email_sanitizer import sanitize_mail_arg
from core.tools.arg_validation import (
    find_invalid_subject,
    is_truncated_json,
    normalize_fio,
)
from core.tools.registry import (
    get_email_arg_keys,
    get_subject_arg_keys,
    tool_accepts_user_query,
)
from core.orchestration.followup import is_followup, build_followup_context

logger = logging.getLogger(__name__)

Retriever = Callable[[str, Optional[str]], Awaitable[List[Document]]]
HistoryFactory = Callable[[str], RedisChatHistory]


class AnswerGenerator:
    """
    Streams answers to the user.

    Dispatch:
      1) empty / polite → instant reply
      2) history in parallel with retrieval (except in llm_only)
      3) tool-check (router)
      4) three outcomes:
           A) tool_calls → tool-flow (tool + RAG context, parallel)
           B) clarification ('?' + <300 chars) → direct reply, retrieval cancelled
           C) otherwise → rag-flow (no "draft" from router)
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

    # ── Public entry point ─────────────────────────────────────

    async def stream(self, question: str, user_id: str = "default") -> AsyncIterator[dict]:
        start_time = time.time()
        logger.debug(f"[{user_id}] 🚀 Начал обработку: {question[:100]}...")

        if not question.strip():
            yield {"type": "response", "text": "Пожалуйста, задайте вопрос."}
            return

        if PoliteDetector.is_polite(question):
            yield {"type": "response", "text": PoliteDetector.reply(question)}
            return

        question_for_llm = truncate_text_by_tokens(question, self.config.MAX_QUESTION_TOKENS)
        if len(question_for_llm) < len(question):
            logger.warning(
                f"[{user_id}] Question обрезан: {len(question)} → {len(question_for_llm)}"
            )

        retrieval_task = None
        if self.config.MODE != "llm_only":
            yield {"type": "status", "text": "🔍 Ищу информацию...\n"}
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

        first_response, tool_messages = await self._tool_check(
            question_for_llm, hist, user_id,
        )

        async for chunk in self._dispatch(
            first_response=first_response,
            tool_messages=tool_messages,
            question=question,
            hist=hist,
            retrieval_task=retrieval_task,
            start_time=start_time,
            user_id=user_id,
        ):
            yield chunk


    async def _dispatch(
        self,
        *,
        first_response: Optional[BaseMessage],
        tool_messages: List[BaseMessage],
        question: str,
        hist: List[BaseMessage],
        retrieval_task: Optional[asyncio.Task],
        start_time: float,
        user_id: str,
    ) -> AsyncIterator[dict]:
        """Route after tool-check: tool_calls → clarification → RAG."""
        # ── Ветка A: tool_calls → tool_flow ─────────────────────
        if first_response and getattr(first_response, "tool_calls", None):
            invalid = find_invalid_subject(first_response.tool_calls)
            if invalid:
                tc_name, key, val = invalid
                logger.warning(
                    f"[{user_id}] tool_call {tc_name}.{key}={val!r} — не похоже "
                    f"на email/логин/ФИО. Отбрасываю tool_calls → RAG."
                )
                first_response = AIMessage(content="", tool_calls=[])

        if first_response and getattr(first_response, "tool_calls", None):
            async for chunk in self._tool_flow(
                    question, user_id, hist, tool_messages, first_response,
                    retrieval_task, start_time,
            ):
                yield chunk
            return

        content = (first_response.content or "").strip() if first_response else ""

        # Branch B: clarification from router
        if content and content.endswith("?") and len(content) < 300:
            logger.info(f"[{user_id}] tool-check → уточнение: {content[:80]!r}")
            if retrieval_task is not None and not retrieval_task.done():
                retrieval_task.cancel()
            self._save_clarification(user_id, question, content)
            yield {"type": "response", "text": content}
            return

        # Branch C: content is noise (rejection) or truncated JSON, fall through to RAG
        if content:
            if is_truncated_json(content):
                logger.warning(
                    f"[{user_id}] tool-check вернул обрезанный JSON "
                    f"(max_tokens?): {content[:80]!r} → RAG"
                )
            else:
                logger.warning(
                    f"[{user_id}] tool-check content без '?': {content[:80]!r}. Отброшен → RAG."
                )

        async for chunk in self._rag_flow(
            question, user_id, hist, retrieval_task, start_time,
        ):
            yield chunk


    def _save_clarification(
        self, user_id: str, question: str, clarification: str,
    ) -> None:
        """Save router clarification to history (next turn sees the Q/A pair)."""
        try:
            h = self.history_factory(user_id)
            h.add_message(HumanMessage(content=question))
            h.add_message(AIMessage(content=clarification))
        except Exception as e:
            logger.warning(f"[{user_id}] Не удалось сохранить router-уточнение: {e}")

    # ── Router (tool-check) ────────────────────────────────────

    async def _tool_check(
        self,
        question: str,
        hist: List[BaseMessage],
        user_id: str,
    ) -> tuple[Optional[BaseMessage], List[BaseMessage]]:
        try:
            last_hint = self.history_factory(user_id).get_last_tool_hint()
        except Exception as e:
            logger.warning(f"[{user_id}] hint unavailable: {e}")
            last_hint = None

        tool_messages: List[BaseMessage] = [
            SystemMessage(content=self.config.QA_PROMPT_TOOL_CHECK_SYSTEM),
        ]

        if last_hint:
            tool_messages.append(SystemMessage(content=(
                f"Предыдущий успешный tool_call (контекст темы, НЕ данные):\n"
                f"  {last_hint}\n\n"
                "Если ТЕКУЩИЙ вопрос — продолжение той же темы (другой субъект, "
                "другой период, другой статус) — вызови ТОТ ЖЕ инструмент, "
                "пересмотрев параметры под текущий вопрос.\n"
                "НЕ копируй значения из hint — они относятся к прошлому субъекту. "
                "Для нового субъекта возьми ФИО/email из текущего вопроса."
            )))

        # History + structured follow-up context
        if hist and is_followup(question, hist):
            # Follow-up: 3 строки структурированного контекста.
            # Это всё, что router'у нужно знать о предыдущем ходе.
            followup_ctx = build_followup_context(hist, question)
            if followup_ctx:
                logger.debug(f"[{user_id}] follow-up: answering clarification")
                tool_messages.append(SystemMessage(content=(
                    f"★ Пользователь отвечает на уточнение:\n{followup_ctx}\n\n"
                    "Если исходный вопрос требовал инструмент, и пользователь дал "
                    "недостающий субъект — вызывай инструмент с полным субъектом из "
                    "ответа. Если уточнение было про предметную область — оставь "
                    "пустой ответ (RAG-система ответит). Новое уточнение — только "
                    "при новой неоднозначности."
                )))

        # НЕ передаём полную историю в router:
        # 8B видит в ней «вопрос → ответ-инструкция» и имитирует паттерн —
        # пишет инструкцию вместо tool_call / пустого ответа.
        # Контекст темы передаётся через `last_hint` выше (если был tool_call).
        # Router нужен только: system prompt + hint + question.

        tool_messages.append(HumanMessage(content=question))

        tool_hist_tokens = sum(count_msg_tokens(m, include_role=True) for m in tool_messages)
        logger.debug(
            f"[{user_id}] 🧠 Tool-check: hint+topic ({tool_hist_tokens} tok, "
            f"hint={bool(last_hint)}, hist={len(hist)})"
        )

        try:
            first_response = await self.models.tool_check_llm.ainvoke(tool_messages)
            return first_response, tool_messages
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка tool-check: {e}")
            return None, tool_messages


    # @staticmethod
    # def _last_ai_text(hist: List[BaseMessage]) -> str:
    #     """Content of the last AI message — for clarification detection."""
    #     for m in reversed(hist):
    #         if getattr(m, "type", None) == "ai":
    #             return ((m.content or "") or "").strip()
    #     return ""

    # ── Branch A: tool-flow ────────────────────────────────────

    async def _tool_flow(
        self,
        question: str,
        user_id: str,
        hist: List[BaseMessage],
        tool_messages: List[BaseMessage],
        first_response: BaseMessage,
        retrieval_task: Optional[asyncio.Task],
        start_time: float,
    ) -> AsyncIterator[dict]:
        # 1. Await retrieval (already running in parallel)
        retrieval_docs = await self._await_retrieval(retrieval_task, user_id, timeout=5.0)

        yield {"type": "status", "text": "🛠️ Выполняю внешний запрос...\n"}

        # 2. Drop router's content (service reasoning)
        if first_response.tool_calls and first_response.content:
            logger.debug(
                f"[{user_id}] tool-flow: отбрасываю content роутера "
                f"({len(first_response.content)} chars)"
            )
            first_response = AIMessage(content="", tool_calls=first_response.tool_calls)
        tool_messages.append(first_response)

        # 3. Sanitize email args
        self._sanitize_tool_args(first_response.tool_calls, question, user_id)

        # 4. Execute tools
        results, attached_markdown = await run_tool_calls_with_attachments(
            first_response.tool_calls,
            self.tool_executor.exec_tool,
        )

        # Sanitize tool results before LLM:
        #   - success → as-is
        #   - error + RAG context available → neutral marker (LLM answers by [Контекст])
        #   - error + no RAG → keep original (user needs to know why data unavailable)
        has_rag = bool(retrieval_docs)
        for tc, result in zip(first_response.tool_calls, results):
            content = self._prepare_tool_result_for_llm(
                tc, result, has_rag=has_rag, user_id=user_id,
            )
            tool_messages.append(ToolMessage(
                content=json.dumps(content, ensure_ascii=False),
                tool_call_id=tc["id"],
            ))

        if attached_markdown:
            logger.info(
                f"[{user_id}] tool-flow: attachments collected "
                f"({len(attached_markdown)} chars)"
            )

        # 5. Save hint for next turn
        self._save_tool_hint(user_id, first_response.tool_calls)

        yield {"type": "status", "text": "🧠 Формирую ответ...\n"}

        # 6. Replace router system prompt with QA prompt
        tool_messages[0] = SystemMessage(
            content=self.prompts.get_system_prompt(self.config.MODE)
        )

        # 7. Attach RAG context (with image placeholders) if budget allows
        engine = ImagePlaceholderEngine()
        await self._attach_rag_context(
            tool_messages, retrieval_docs, engine, hist, question, user_id,
        )

        log_prompt_stats(user_id, tool_messages, branch="tool-flow")
        log_full_messages(user_id, tool_messages, branch="tool-flow")
        self.tool_executor.validate_tool_calls(tool_messages, user_id)

        attachments = self._collect_attachments(retrieval_docs)

        # 8. Stream LLM
        async for chunk in self._stream_llm(
            question=question,
            messages=tool_messages,
            engine=engine,
            attachments=attachments,
            user_id=user_id,
            start_time=start_time,
            flow_label="TOOL-FLOW",
            yield_first_token_status=False,
            attached_markdown=attached_markdown,
            extra_metrics={
                "tools": str([tc["name"] for tc in first_response.tool_calls]),
            },
        ):
            yield chunk

    async def _await_retrieval(
        self, task: Optional[asyncio.Task], user_id: str, timeout: float = 5.0,
    ) -> List[Document]:
        """Await retrieval with timeout. Returns [] when disabled or on failure."""
        if task is None:
            return []
        try:
            docs = await asyncio.wait_for(task, timeout=timeout)
            logger.info(f"[{user_id}] tool-flow: retrieval вернул {len(docs)} docs")
            return docs
        except asyncio.TimeoutError:
            logger.warning(f"[{user_id}] tool-flow: retrieval timeout ({timeout}s)")
            if not task.done():
                task.cancel()
            return []
        except Exception as e:
            logger.warning(f"[{user_id}] tool-flow: retrieval error: {e}")
            return []


    def _sanitize_tool_args(
            self, tool_calls: list, question: str, user_id: str,
    ) -> None:
        """
        Нормализация args перед вызовом tool:
          - email args (sender, recipient, user_identifier) — sanitize_mail_arg
            (исправляет транслитерацию, пробелы, сверяет с user_query)
          - subject args (не email) — normalize_fio (Title Case):
            "иванов иван" → "Иванов Иван"
        """
        for tc in tool_calls:
            args = dict(tc.get("args") or {})

            # 1. Email args — sanitize (пропустит ФИО: sanitize_mail_arg возвращает как есть)
            email_keys = get_email_arg_keys(tc["name"])
            for key in email_keys:
                original = args.get(key)
                if not original:
                    continue
                cleaned = sanitize_mail_arg(original, user_query=question)
                if cleaned and cleaned != original:
                    logger.warning(
                        f"[{user_id}] tool_call {tc['name']}.{key}: "
                        f"{original!r} -> {cleaned!r}"
                    )
                    args[key] = cleaned

            # 2. Subject args (не email) — normalize FIO (Title Case)
            subject_keys = get_subject_arg_keys(tc["name"])
            for key in subject_keys:
                if key in email_keys:
                    continue
                original = args.get(key)
                if not original:
                    continue
                normalized = normalize_fio(str(original))
                if normalized != original:
                    logger.debug(
                        f"[{user_id}] tool_call {tc['name']}.{key}: "
                        f"normalize FIO {original!r} -> {normalized!r}"
                    )
                    args[key] = normalized

            # 3. user_query — только для tool'ов, чей signature принимает его
            # (check_mail_logs). get_exchange_mailbox_info НЕ принимает —
            # передача вызывала TypeError «unexpected keyword argument user_query».
            if tool_accepts_user_query(tc["name"]):
                args["user_query"] = question

            if args:
                tc["args"] = args


    @staticmethod
    def _prepare_tool_result_for_llm(
        tc: dict, result: Any, *, has_rag: bool, user_id: str,
    ) -> Any:
        """
        Подготовить tool_result для LLM.

        - Успех → как есть.
        - Ошибка + есть RAG-контекст → нейтральный `{"status": "no_data"}`.
          LLM не видит деталей ошибки, отвечает по [Контексту].
        - Ошибка + нет RAG-контекста → оригинал. Пользователю нужна причина
          («пользователь не найден, уточните email»).
        """
        if not isinstance(result, dict):
            return result

        is_error = "error" in result or result.get("status") == "error"
        if not is_error:
            return result

        err_msg = str(result.get("error", "?"))[:200]
        logger.warning(
            f"[{user_id}] tool {tc['name']} error: {err_msg!r}"
        )

        if not has_rag:
            # Нет RAG — оставляем ошибку: пользователю полезно знать причину
            return result

        # RAG есть — скрываем технические детали от LLM
        return {
            "status": "no_data",
            "note": (
                "Инструмент не вернул данных. "
                "Используй [Контекст] для ответа; если данных нет и в контексте — "
                "коротко скажи «информация недоступна», без технических подробностей."
            ),
        }


    def _save_tool_hint(self, user_id: str, tool_calls: list) -> None:
        """Save last tool_call hint for next turn."""
        if not tool_calls:
            return
        try:
            tc0 = tool_calls[0]
            hint = format_tool_hint(tc0["name"], tc0.get("args") or {})
            self.history_factory(user_id).set_last_tool_hint(hint)
            logger.debug(f"[{user_id}] tool-flow: hint saved: {hint}")
        except Exception as e:
            logger.warning(f"[{user_id}] tool-flow: save hint failed: {e}")

    async def _attach_rag_context(
        self,
        tool_messages: List[BaseMessage],
        retrieval_docs: List[Document],
        engine: ImagePlaceholderEngine,
        hist: List[BaseMessage],
        question: str,
        user_id: str,
    ) -> None:
        """Append RAG context (with placeholders) if budget allows."""
        if not retrieval_docs:
            return

        already_used = sum(count_msg_tokens(m, include_role=True) for m in tool_messages)
        rag_budget = (
            self.config.MAX_CONTEXT_TOKENS
            - already_used
            - self.config.RESERVED_FOR_COMPLETION
        )
        logger.info(
            f"[{user_id}] tool-flow budget: already_used={already_used} tok, "
            f"rag_budget={rag_budget} tok (max_context={self.config.MAX_CONTEXT_TOKENS}, "
            f"completion_reserve={self.config.RESERVED_FOR_COMPLETION})"
        )
        log_prompt_stats(user_id, tool_messages, branch="tool-flow/pre-rag")

        if rag_budget <= self.config.MIN_DOC_TOKEN:
            logger.warning(
                f"[{user_id}] tool-flow: RAG-контекст пропущен — "
                f"rag_budget={rag_budget} ≤ MIN_DOC_TOKEN={self.config.MIN_DOC_TOKEN}"
            )
            return

        try:
            docs_llm = engine.replace_urls(retrieval_docs)
            if engine.placeholder_count:
                logger.debug(
                    f"[{user_id}] tool-flow: {engine.placeholder_count} image URLs → placeholders"
                )

            rag_context, _, _ = self.prompts.build_context(
                docs_llm, hist, question, available_override=rag_budget,
            )
            if not rag_context.strip():
                logger.info(f"[{user_id}] tool-flow: RAG-контекст пуст")
                return

            tool_messages.append(SystemMessage(content=(
                "Контекст из внутренних документов для ответа на часть вопроса, "
                "НЕ покрытую инструментами:\n"
                f"{rag_context}\n\n"
                "★ Ответь на ВСЕ части вопроса: и ту, что покрыта ToolMessage, "
                "и ту, что относится к этому контексту. "
                "Значения из контекста (IP, модели, расположения) приводи полностью."
            )))
            logger.info(
                f"[{user_id}] tool-flow: RAG-контекст добавлен "
                f"({len(rag_context)} chars, ~{count_tokens(rag_context)} tok)"
            )
        except Exception as e:
            logger.warning(f"[{user_id}] tool-flow: не удалось построить RAG-контекст: {e}")

    # ── Branch B: RAG-flow ─────────────────────────────────────

    async def _rag_flow(
        self,
        question: str,
        user_id: str,
        hist: List[BaseMessage],
        retrieval_task: Optional[asyncio.Task],
        start_time: float,
    ) -> AsyncIterator[dict]:
        docs = []
        if retrieval_task is not None:
            yield {"type": "status", "text": "📚 Ищу документы...\n"}

            try:
                docs = await retrieval_task
                logger.debug(f"[{user_id}] ✅ Найдено {len(docs)} документов")
            except Exception as e:
                logger.exception(f"[{user_id}] ❌ Ошибка поиска: {e}")
                yield {"type": "error", "text": "Ошибка при поиске документов."}
                return

            # Follow-up retry if retrieval empty and history exists
            if not docs and hist:
                docs = await self._followup_retry(question, user_id, hist)

            if not docs:
                if self.config.MODE == "rag":
                    yield {"type": "info", "text": "Информация не найдена."}
                    return
                logger.info(f"[{user_id}] Нет документов — режим {self.config.MODE}")
                docs = []

            yield {"type": "status", "text": "✅ Документы найдены. Формирую ответ...\n"}

        # Replace URLs with placeholders
        engine = ImagePlaceholderEngine()
        docs_llm = engine.replace_urls(docs)
        if engine.placeholder_count:
            logger.debug(
                f"[{user_id}] rag-flow: {engine.placeholder_count} image URLs → placeholders"
            )

        # Build context
        try:
            context, truncated_history, history_summary = self.prompts.build_context(
                docs_llm, hist, question,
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

        attachments = self._collect_attachments(docs)

        log_prompt_stats(user_id, messages, branch="RAG")
        log_full_messages(user_id, messages, branch="RAG")

        async for chunk in self._stream_llm(
            question=question,
            messages=messages,
            engine=engine,
            attachments=attachments,
            user_id=user_id,
            start_time=start_time,
            flow_label="RAG-FLOW",
            yield_first_token_status=True,
        ):
            yield chunk

    async def _followup_retry(
        self, question: str, user_id: str, hist: List[BaseMessage],
    ) -> List[Document]:
        """Retry retrieval with combined (last_human + question)."""
        last_human = next(
            (m.content for m in reversed(hist) if m.type == "human"),
            None,
        )
        if not last_human or last_human.strip() == question.strip():
            return []

        combined = f"{last_human} {question}"
        logger.info(
            f"[{user_id}] 🔁 follow-up retry: "
            f"{last_human[:50]!r} + {question[:50]!r}"
        )
        try:
            docs = await self.retriever(combined, user_id)
            logger.info(f"[{user_id}] 🔁 follow-up retry → docs={len(docs)}")
            return docs
        except Exception as e:
            logger.warning(f"[{user_id}] follow-up retry failed: {e}")
            return []

    def _collect_attachments(self, docs: List[Document]) -> List[Dict[str, str]]:
        """Collect unique image attachments from docs."""
        attachments: List[Dict[str, str]] = []
        seen: set = set()
        for d in docs:
            for url in d.metadata.get("image_urls", []) or []:
                if url in seen:
                    continue
                seen.add(url)
                attachments.append({
                    "url": url,
                    "title": d.metadata.get("title", ""),
                    "source": d.metadata.get("source", ""),
                })
        return attachments

    # ── Shared LLM streaming pipeline ──────────────────────────

    async def _stream_llm(
        self,
        *,
        question: str,
        messages: List[BaseMessage],
        engine: ImagePlaceholderEngine,
        attachments: List[Dict[str, str]],
        user_id: str,
        start_time: float,
        flow_label: str,
        yield_first_token_status: bool = False,
        attached_markdown: Optional[str] = None,
        extra_metrics: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[dict]:
        """
        Shared streaming pipeline:
          1. Stream tokens, expanding placeholders in-flight
          2. Yield response chunks (with buffer batching)
          3. Log metrics on the emitted text
          4. Save history (image URLs stripped)
          5. Yield attachments fallback if LLM dropped images inline

        `attached_markdown` — tool-flow side-channel (tables), appended after main content,
        NOT saved to history.
        """
        llm_start = time.time()
        full = ""
        buffer = ""
        ttft = 0.0
        first_token = False
        pending = ""
        emails = AnswerEmailFormatter(messages)

        if not self.llm_limiter.is_available():
            yield {"type": "status", "text": "⏳ Ожидаю свободный слот LLM...\n"}

        try:
            async with self.llm_limiter.acquire(user_id=user_id):
                async for chunk in self.models.llm.astream(messages):
                    content = chunk.content
                    if not content:
                        continue

                    if not first_token:
                        ttft = time.time() - llm_start
                        first_token = True
                        logger.debug(
                            f"[{user_id}] ⚡ [{flow_label}] Первый токен за {ttft:.2f}с"
                        )
                        if yield_first_token_status:
                            yield {"type": "status", "text": "🧠 Генерирую ответ...\n"}

                    out, pending = engine.expand_streaming(pending + content)
                    if out:
                        buffer += out
                        if len(buffer) > 50 or any(c in out for c in ".!?\n"):
                            ready, buffer = emails.split(buffer)
                            if ready:
                                full += ready
                                yield {"type": "response", "text": ready}

                ready, _ = emails.split(buffer + engine.expand(pending), final=True)
                if ready:
                    full += ready
                    yield {"type": "response", "text": ready}

        except RateLimitExceeded as e:
            if attached_markdown:
                yield {"type": "response", "text": attached_markdown}
            logger.warning(f"[{user_id}] Rate limit ({flow_label}): {e}")
            yield {"type": "error", "text": str(e)}
            return

        except Exception as e:
            if attached_markdown:
                yield {"type": "response", "text": attached_markdown}
            logger.exception(f"[{user_id}] ❌ Генерация ({flow_label}): {e}")
            yield {"type": "error", "text": "Произошла ошибка при генерации ответа."}
            return

        llm_only_reply = full

        # Append attached markdown (tool-flow) — not saved to history
        if attached_markdown:
            suffix = f"\n\n{attached_markdown}"
            full += suffix
            yield {"type": "response", "text": suffix}

        # Metrics + history
        if llm_only_reply.strip():
            self._log_metrics(
                user_id, flow_label, llm_only_reply, attached_markdown,
                ttft, llm_start, start_time, extra_metrics=extra_metrics,
            )
            self._save_history(user_id, question, llm_only_reply)

        # Attachments fallback (if LLM dropped images inline)
        if attachments:
            missing = engine.missing_attachments(attachments, full)
            if missing:
                yield {"type": "attachments", "items": missing}
            else:
                logger.debug(
                    f"[{user_id}] {flow_label}: attachments — "
                    f"все {len(attachments)} уже inline или из неиспользованных источников"
                )

        logger.debug(f"[{user_id}] 🎯 {flow_label}: {time.time() - start_time:.2f}с")

    def _log_metrics(
        self,
        user_id: str,
        flow_label: str,
        llm_only_reply: str,
        attached_markdown: Optional[str],
        ttft: float,
        llm_start: float,
        start_time: float,
        extra_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Log streaming metrics in unified format."""
        generated_tokens = count_tokens(llm_only_reply)
        attachment_tokens = count_tokens(attached_markdown) if attached_markdown else 0
        gen_time = time.time() - llm_start
        decode_time = max(gen_time - ttft, 0.001)
        decode_tps = generated_tokens / decode_time
        total_time = time.time() - start_time

        parts = [f"{generated_tokens} tok"]
        if attachment_tokens:
            parts.append(f"+{attachment_tokens} tok attach")
        if extra_metrics:
            for k, v in extra_metrics.items():
                parts.append(f"{k}={v}")
        parts.append(f"TTFT={ttft:.2f}s")
        parts.append(f"decode={decode_time:.2f}s")
        parts.append(f"decode_tok/s={decode_tps:.0f}")
        parts.append(f"{flow_label.lower()}={total_time:.2f}s")

        logger.info(f"[{user_id}] 📊 {flow_label}: " + " | ".join(parts))

    def _save_history(self, user_id: str, question: str, reply: str) -> None:
        """Save Q/A pair to history (image URLs stripped)."""
        try:
            h = self.history_factory(user_id)
            h.add_message(HumanMessage(content=question))
            h.add_message(AIMessage(content=ImagePlaceholderEngine.strip_urls(reply)))
        except Exception as e:
            logger.exception(f"[{user_id}] ❌ Ошибка сохранения истории: {e}")