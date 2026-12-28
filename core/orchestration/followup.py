# core/orchestration/followup.py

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

"""
Follow-up detection and structured context for the tool-check router.

8B router doesn't recognize that the user is answering a clarification
(e.g. «личный» after «личный или общий?»). Instead of asking it to
"reconstruct the original question from history" — deterministic
Python detection + 3-line structured context.
"""

from typing import List

from langchain_core.messages import BaseMessage

_MAX_FOLLOWUP_WORDS = 4


def is_followup(question: str, hist: List[BaseMessage]) -> bool:
    """
    True — пользователь отвечает на уточнение AI.

    Критерии:
      - вопрос короткий (≤4 слов) — ответ-реплика, а не новый запрос
      - последнее AI-сообщение в истории оканчивается на '?'
    """
    if not question or not question.strip():
        return False
    if len(question.strip().split()) > _MAX_FOLLOWUP_WORDS:
        return False

    for m in reversed(hist):
        if getattr(m, "type", None) == "ai":
            return (m.content or "").strip().endswith("?")
    return False


def build_followup_context(hist: List[BaseMessage], answer: str) -> str:
    """
    Извлекает 3 строки из истории:
      - Исходный вопрос (human до AI-уточнения)
      - Уточнение AI
      - Ответ пользователя (текущий)

    Returns "" если история не содержит уточнения.
    """
    if not hist:
        return ""

    last_ai_idx = None
    for i in range(len(hist) - 1, -1, -1):
        if getattr(hist[i], "type", None) == "ai":
            last_ai_idx = i
            break
    if last_ai_idx is None:
        return ""

    clarification = (hist[last_ai_idx].content or "").strip()
    if not clarification.endswith("?"):
        return ""

    original_q = ""
    for i in range(last_ai_idx - 1, -1, -1):
        if getattr(hist[i], "type", None) == "human":
            original_q = (hist[i].content or "").strip()
            break

    return (
        f"Исходный вопрос: {original_q}\n"
        f"AI уточнила: {clarification}\n"
        f"Пользователь ответил: {answer}"
    )