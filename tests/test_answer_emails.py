import asyncio
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, ToolMessage

from core.common.text import AnswerEmailFormatter
from core.models.rate_limiter import LLMRateLimiter
from core.orchestration.answer_generator import AnswerGenerator
from core.orchestration.image_placeholders import ImagePlaceholderEngine


def test_formatting_preserves_urls_punctuation_and_incomplete_addresses_at_every_split():
    formatter = AnswerEmailFormatter([HumanMessage(content="a.b+tag@help-desk.test")])
    url = "[FAQ](https://help-desk.test/v1.2/a-b?q=x.y)"
    text = f"См. {url}. Почта: A. b+tag@help- desk. test. Далее - a.b+tag@help-desk.test, a. b"
    expected = f"См. {url}. Почта: A.b+tag@help-desk.test. Далее - a.b+tag@help-desk.test, a. b"
    for index in range(len(text) + 1):
        ready, pending = formatter.split(text[:index])
        rest, pending = formatter.split(pending + text[index:], final=True)
        assert ready + rest == expected
        assert pending == ""


def test_unrecognized_address_is_not_joined_to_a_preceding_initial():
    formatter = AnswerEmailFormatter([HumanMessage(content="a.b@example.test")])
    text = "A. b@example.testing"
    ready, pending = formatter.split("A. b@example.test")
    rest, _ = formatter.split(pending + "ing", final=True)
    assert ready + rest == text


@pytest.mark.parametrize(
    "source, label, chunks, address",
    [
        (
            ToolMessage(content='{"email":"i.ivanov@example-corp.test"}', tool_call_id="call"),
            "TOOL-FLOW",
            ["i.", " ivanov", "@example-", " corp.", " test"],
            "i.ivanov@example-corp.test",
        ),
        (
            HumanMessage(content="Контекст:\nПочта: support@example-corp.test"),
            "RAG-FLOW",
            list("support@example- corp. test"),
            "support@example-corp.test",
        ),
    ],
)
def test_stream_preserves_addresses_in_response_and_history(source, label, chunks, address):
    prefix = "Адрес для обращений в техническую поддержку компании: "
    url = "https://help.example.test/how-to"
    image = f"![Help]({url})"
    engine = ImagePlaceholderEngine()
    engine.replace_urls([Document(page_content=image)])

    async def stream(messages):
        for part in [prefix, *chunks, ". Далее: !", "[IMG_0]"]:
            yield SimpleNamespace(content=part)

    history = Mock()
    generator = AnswerGenerator(
        config=None, retriever=None, history_factory=lambda _: history,
        models=SimpleNamespace(llm=SimpleNamespace(astream=stream)),
        prompts=None, tool_executor=None, limiter=LLMRateLimiter(),
    )
    generator._log_metrics = Mock()  # No tokenizer or external services needed.

    async def collect():
        return [chunk async for chunk in generator._stream_llm(
            question="Куда писать?", messages=[source], engine=engine, attachments=[],
            user_id="test", start_time=time.time(), flow_label=label,
        )]

    responses = asyncio.run(collect())
    assert "".join(item["text"] for item in responses) == f"{prefix}{address}. Далее: {image}"
    assert history.add_message.call_args.args[0].content == f"{prefix}{address}. Далее:"
