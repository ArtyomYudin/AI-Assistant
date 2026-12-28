# core/orchestration/image_placeholders.py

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
Image URL placeholder engine for LLM context.

Problem: 8B models retype long image URLs (with content hashes) with typos,
breaking image links in answers.

Solution: replace real URLs with short ![IMG_N] placeholders in context.
LLM copies placeholders (short, no risk), server expands them back.

Usage per request:
    engine = ImagePlaceholderEngine()
    docs_llm = engine.replace_urls(docs)     # docs → context for LLM
    # ... LLM works with docs_llm ...
    # streaming: out, pending = engine.expand_streaming(pending + chunk)
    # final:     full = engine.expand(full)
    # fallback:  missing = engine.missing_attachments(attachments, full)
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from langchain_core.documents import Document

# ![alt](url) — markdown image (greedy alt, non-greedy url)
_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
# ![IMG_0], ![IMG_1], ...
_PLACEHOLDER_RE = re.compile(r"!\[IMG_(\d+)\]")
_PLACEHOLDER_OPEN = "!["    # short marker — handles split across chunks
_PLACEHOLDER_CLOSE = "]"
_MAX_PENDING = 100          # cap for unclosed placeholder pending buffer (chars)

# Все возможные частичные префиксы плейсхолдера.
# `!?[IMG_\d+]` → префикс может начаться с `!` или `[`, и продолжаться
# до полной последовательности `![IMG_`.
_PARTIAL_PREFIXES = (
    "!", "![", "![I", "![IM", "![IMG", "![IMG_",
    "[", "[I", "[IM", "[IMG", "[IMG_",
)
_EMPTY_IMG_RE = re.compile(r"!\[\s*\]\(?\s*\)?")  # ![] или ![]()



def _clean_empty_images(text: str) -> str:
    """Убирает пустой markdown-маркер ![](url) / ![] / ![]() — от LLM-галлюцинаций."""
    if not text or "![" not in text:
        return text
    return _EMPTY_IMG_RE.sub("", text)


def _partial_prefix_len(text: str) -> int:
    """Длина самого длинного суффикса text, который может стать частью `![IMG_N]`."""
    max_len = min(len(text), len("![IMG_"))
    for length in range(max_len, 0, -1):
        if text[-length:] in _PARTIAL_PREFIXES:
            return length
    return 0



class ImagePlaceholderEngine:
    """
    Per-request engine for ![IMG_N] placeholder lifecycle.

    Stateful: tracks placeholder → real URL mapping for one request.
    Not thread-safe (one instance per request).
    """

    def __init__(self) -> None:
        self._map: Dict[str, Dict[str, str]] = {}   # idx → {url, alt, title, source}
        self._counter = 0

    # ── Public properties ──────────────────────────────────────

    @property
    def placeholder_count(self) -> int:
        return len(self._map)

    # ── Replace (docs → LLM context) ──────────────────────────

    def replace_urls(self, docs: List[Document]) -> List[Document]:
        """
        Replace ![alt](url) → ![IMG_N] in page_content of each document.
        Originals are not mutated (metadata copied).
        """
        if not docs:
            return docs

        result: List[Document] = []
        for doc in docs:
            meta = doc.metadata

            def _replace(m: re.Match, _meta=meta) -> str:
                alt, url = m.group(1), m.group(2)
                idx = str(self._counter)
                self._counter += 1
                self._map[idx] = {
                    "url": url,
                    "alt": alt or "Image",
                    "title": _meta.get("title", ""),
                    "source": _meta.get("source", ""),
                }
                return f"![IMG_{idx}]"

            new_page = _IMG_RE.sub(_replace, doc.page_content)
            result.append(Document(page_content=new_page, metadata=dict(meta)))

        return result

    # ── Expand (placeholders → real URLs) ─────────────────────

    def expand(self, text: str) -> str:
        """Replace all ![IMG_N] → ![alt](url). Unknown placeholders unchanged."""
        def _replace(m: re.Match) -> str:
            info = self._map.get(m.group(1))
            if not info:
                return m.group(0)
            return f"![{info['alt']}]({info['url']})"
        return _PLACEHOLDER_RE.sub(_replace, text)

    def expand_streaming(self, pending: str) -> tuple[str, str]:
        """
        Expand complete placeholders in `pending`. **Hold tail** that could
        become a placeholder in the next chunk (e.g. `![` or `[IMG`).

        This is critical for token-by-token streaming: LLM often emits `!`
        and `[IMG_0]` in different chunks. Without holding the partial
        prefix, we flush `!` immediately and the placeholder doesn't match.
        """
        out = ""
        while pending:
            idx = pending.find(_PLACEHOLDER_OPEN)  # _PLACEHOLDER_OPEN = "[IMG_"

            if idx == -1:
                # Полного префикса нет — держим partial tail
                hold = _partial_prefix_len(pending)
                if hold > 0:
                    out += pending[:-hold]
                    pending = pending[-hold:]
                else:
                    out += pending
                    pending = ""
                break

            # Есть [IMG_ — захватываем предшествующий `!` если он рядом
            start = idx - 1 if idx > 0 and pending[idx - 1] == "!" else idx
            if start > 0:
                out += pending[:start]
                pending = pending[start:]

            # Ищем закрывающий `]`
            close = pending.find(_PLACEHOLDER_CLOSE)  # "]"
            if close == -1:
                # Плейсхолдер не закрыт в этом chunk — держим до следующего
                if len(pending) > _MAX_PENDING:  # safety cap (100)
                    out += pending
                    pending = ""
                break

            candidate = pending[:close + 1]
            m = _PLACEHOLDER_RE.fullmatch(candidate)  # !?\[IMG_(\d+)\]
            if not m:
                out += candidate
                pending = pending[close + 1:]
                continue

            info = self._map.get(m.group(1))
            if info:
                out += f"![{info['alt']}]({info['url']})"
            else:
                out += candidate  # неизвестный idx — оставляем как есть
            pending = pending[close + 1:]

        return out, pending

    # ── Filtering (attachments fallback) ──────────────────────

    def missing_attachments(
        self,
        attachments: List[Dict[str, str]],
        full_text: str,
    ) -> List[Dict[str, str]]:
        """
        Attachments to show as fallback when LLM dropped images inline.

        Rules:
        - Skip URLs already inline in full_text
        - Skip sources LLM didn't reference (no URL from that source in full_text)
        - Empty result if LLM didn't reference any placeholder (avoid noise)
        """
        if not attachments:
            return []

        used_sources = {
            info["source"]
            for info in self._map.values()
            if info.get("source") and info.get("url") and info["url"] in full_text
        }
        if not used_sources:
            return []

        missing: List[Dict[str, str]] = []
        for a in attachments:
            url = a.get("url")
            if not url or url in full_text:
                continue
            if (a.get("source") or "") not in used_sources:
                continue
            missing.append(a)
        return missing

    # ── Strip (history — no URLs) ─────────────────────────────

    # @staticmethod
    # def strip_urls(text: str) -> str:
    #     """Replace ![alt](url) → [alt] or [скриншот] — for LLM history."""
    #     def _replace(m: re.Match) -> str:
    #         alt = (m.group(1) or "").strip()
    #         if alt and alt.lower() not in ("image", "img"):
    #             return f"[{alt}]"
    #         return "[скриншот]"
    #     return _IMG_RE.sub(_replace, text)

    @staticmethod
    def strip_urls(text: str) -> str:
        """Убрать все маркеры картинок из текста — для истории LLM."""
        out = _IMG_RE.sub("", text)  # ![alt](url) → ""
        out = _PLACEHOLDER_RE.sub("", out)  # ![IMG_N] / [IMG_N] → ""
        # схлопнуть лишние пустые строки (от удалённых картинок)
        out = re.sub(r"\n{3,}", "\n\n", out)
        return out.strip()