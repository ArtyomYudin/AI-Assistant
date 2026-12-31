from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from core.orchestration import answer_generator as answers


class RetrievalModeTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.history = [SimpleNamespace(type="human", content="Previous question")]
        history = Mock()
        history.get_messages.return_value = self.history
        self.answer = answers.AnswerGenerator(
            config=SimpleNamespace(MODE="llm_only", MAX_QUESTION_TOKENS=100),
            retriever=AsyncMock(return_value=[]),
            history_factory=Mock(return_value=history),
            models=Mock(),
            prompts=Mock(),
            tool_executor=Mock(),
            limiter=Mock(),
        )
        self.answer.prompts.build_context.return_value = ("", self.history, None)
        self.answer.prompts.build_messages.return_value = []
        self.answer._tool_check = AsyncMock(return_value=(None, []))

        async def stream_llm(**kwargs):
            yield {"type": "response", "text": "Answer"}

        self.answer._stream_llm = stream_llm

    async def collect(self):
        with patch.object(answers, "truncate_text_by_tokens", side_effect=lambda q, _: q):
            return [chunk async for chunk in self.answer.stream("What about tomorrow?")]

    async def test_llm_only_skips_search_and_followup_with_history(self):
        chunks = await self.collect()
        self.answer.retriever.assert_not_called()
        self.answer.prompts.build_context.assert_called_once_with(
            [], self.history, "What about tomorrow?"
        )
        self.assertEqual(self.answer.prompts.build_messages.call_args.kwargs["mode"], "llm_only")
        self.assertEqual(chunks[-1], {"type": "response", "text": "Answer"})

    async def test_llm_only_clarification_has_no_search_to_cancel(self):
        clarification = SimpleNamespace(content="Which city?")
        self.answer._tool_check.return_value = (clarification, [])
        with patch.object(self.answer, "_save_clarification"):
            chunks = await self.collect()
        self.answer.retriever.assert_not_called()
        self.assertEqual(chunks[-1]["text"], "Which city?")

    async def test_tool_flow_does_not_wait_for_disabled_retrieval(self):
        with patch.object(answers.asyncio, "wait_for") as wait:
            self.assertEqual(await self.answer._await_retrieval(None, "default"), [])
            wait.assert_not_called()

    async def test_other_modes_still_retry_empty_search_with_history(self):
        for mode, result in (("rag", "info"), ("hybrid", "response")):
            with self.subTest(mode=mode):
                self.answer.config.MODE = mode
                self.answer.retriever.reset_mock()
                chunks = await self.collect()
                self.assertEqual(self.answer.retriever.await_count, 2)
                self.assertEqual(chunks[-1]["type"], result)
