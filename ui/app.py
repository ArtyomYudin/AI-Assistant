# gradio/app.py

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
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from starlette.responses import FileResponse

import config.logging_config # noqa: F401 — настраивает логи ДО core.*
import json
import uuid
import logging

import gradio as gr

from config.rag_config import RAGConfig
from core.rag_core import RAGCore

logger = logging.getLogger(__name__)

cfg = RAGConfig()
core: RAGCore | None = None
_warmed_up = False

DEBUG = cfg.GRADIO_DEBUG
GRADIO_USER = cfg.GRADIO_USER
GRADIO_PASSWORD = cfg.GRADIO_PASSWORD


# ─── Инициализация ─────────────────────────────────────────────
async def init_rag():
    global core
    if core is not None:
        return core

    new_core = RAGCore(cfg)
    await new_core.collection_manager.build_router()
    new_core.create_retriever(k=cfg.K, fetch_k=cfg.FETCH_K)
    new_core.create_qa_generator()
    core = new_core
    logger.info("RAGCore создан (loop=%s)", id(asyncio.get_running_loop()))
    return new_core


async def init_rag_and_warmup():
    """Прогрев в том же event loop, что использует Gradio."""
    global _warmed_up
    rag = await init_rag()
    if not _warmed_up:
        await rag.warmup()
        _warmed_up = True
    # return rag


def new_session_id() -> str:
    return f"gradio_{uuid.uuid4().hex[:12]}"


# ─── Диалог ───────────────────────────────────────────────────
def _render_attachments_md(attachments: list[dict], base_url: str = "") -> str:
    """
    Рендер вложений в markdown для Gradio ChatInterface.
    base_url — префикс для относительных URL (`/static/...`).
    Если пусто — используется URL как есть (работает, когда Gradio
    раздаёт static сам; иначе картинка не загрузится, но UI не упадёт).
    """
    if not attachments:
        return ""
    base = base_url.rstrip("/")
    parts = ["\n\n---\n**📷 Скриншоты:**\n"]
    for a in attachments:
        url = a.get("url") or ""
        title = a.get("title") or ""
        if not url:
            continue
        if base and url.startswith("/"):
            full_url = f"{base}{url}"
        else:
            full_url = url
        alt = title.replace("]", "").replace("[", "") if title else "скриншот"
        parts.append(f"\n![{alt}]({full_url})\n")
    return "".join(parts)


async def chat_answer_stream(message: str, history: list, session_id: str):
    if not session_id:
        session_id = new_session_id()
    rag = await init_rag()

    full = ""
    buffer = ""
    attachments: list[dict] = []

    async for chunk in rag.qa_chain_with_history(message, user_id=session_id):
        # legacy: если пришла строка (не должно, но на всякий случай)
        if not isinstance(chunk, dict):
            buffer += str(chunk)
            continue

        ctype = chunk.get("type")

        # ── attachments: копим, не падаем на отсутствии "text" ──
        if ctype == "attachments":
            items = chunk.get("items") or []
            if items:
                attachments.extend(items)
            continue

        # ── status/info/error → в тот же buffer (видны пользователю) ──
        text = chunk.get("text") or ""
        if not text:
            continue

        buffer += text
        if len(buffer) >= 10:
            full += buffer
            buffer = ""
            yield full

    if buffer:
        full += buffer

    if attachments:
        # base_url из конфига (см. ниже) — для случая, когда Gradio и FastAPI
        # на разных портах/хостах
        full += _render_attachments_md(
            attachments,
            base_url=getattr(cfg, "STATIC_IMAGES_BASE_URL", "") or "",
        )

    if full:
        yield full


# ─── Тестовый вопрос с метриками (только при DEBUG=true) ──────
async def test_answer_stream(message: str, keywords_csv: str, session_id: str):
    from core.common.eval import stream_answer_and_evaluate   # ленивый импорт

    if not session_id:
        session_id = new_session_id()
    rag = await init_rag()
    expected = [k.strip() for k in (keywords_csv or "").split(",") if k.strip()]

    full = ""
    async for part in stream_answer_and_evaluate(
        rag, message, expected, session_id=session_id
    ):
        if "[METRICS]" in part:
            text_part, metrics_part = part.split("[METRICS]", 1)
            full += text_part
            try:
                m = json.loads(metrics_part.strip())
                pretty = (
                    f"\n\n⏱ {m['duration_sec']}s | "
                    f"Ключевые: {m['keywords_found']}/{m['keywords_total']} | "
                    f"Покрытие: {m['coverage_percent']}%\n"
                    f"Детали: {m['found_map']}"
                )
                yield full + pretty
            except (json.JSONDecodeError, KeyError, TypeError):
                yield full + "\n\n[Не удалось распарсить метрики]"
        else:
            full += part
            yield full


# ─── UI ───────────────────────────────────────────────────────
with gr.Blocks(title="RAG — Internal UI") as demo:
    gr.Markdown("## 🔎 RAG QA — внутренний инструмент")
    gr.Markdown(
        "⚠️ Только для разработчиков и тестирования. "
        "Продовый RAG — через `/ask/stream` с JWT."
    )

    sid_state = gr.State()
    # Инициализируем уникальный session_id на каждую сессию браузера
    demo.load(fn=new_session_id, inputs=None, outputs=sid_state)

    # Прогрев в Gradio-loop (а не в отдельном через new_event_loop)
    demo.load(fn=init_rag_and_warmup, inputs=None, outputs=None)

    with gr.Tab("Диалог"):
        gr.ChatInterface(
            fn=chat_answer_stream,
            additional_inputs=[sid_state],
            title="QA",
        )

    if DEBUG:
        with gr.Tab("Тестовый вопрос (DEBUG)"):
            prompt = gr.Textbox(label="Вопрос")
            keywords = gr.Textbox(
                label="Ожидаемые ключевые слова (через запятую)",
                placeholder="172.20.58.11, E12A, левое крыло",
            )
            out = gr.Textbox(label="Стрим ответа + метрики", lines=12)
            btn = gr.Button("Проверить и стримить")
            btn.click(
                fn=test_answer_stream,
                inputs=[prompt, keywords, sid_state],
                outputs=out,
            )

static_dir = Path(cfg.PROJECT_ROOT) / "static"

@demo.app.get("/static/images/{path:path}")
async def serve_static_images(path: str):
    file_path = static_dir / "images" / path
    if not file_path.exists() or not file_path.is_file():
        return FileResponse(status_code=404)
    return FileResponse(str(file_path))

if __name__ == "__main__":
    launch_kwargs = {
        "server_name": "127.0.0.1",
        "server_port": 7860,
    }
    if GRADIO_USER and GRADIO_PASSWORD:
        launch_kwargs["auth"] = [(GRADIO_USER, GRADIO_PASSWORD)]
        logger.info("Basic-auth включён для %s", GRADIO_USER)
    else:
        logger.warning("GRADIO_USER/GRADIO_PASSWORD не заданы — запуск без auth")

    demo.queue().launch(**launch_kwargs)