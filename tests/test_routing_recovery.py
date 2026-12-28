import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from openai import APITimeoutError
from openai.types.chat import ChatCompletion

from agent.llm import LLMClient
from agent.telemetry import Trace
from agent.orchestrator import run_research
from agent.rag.reranking.reranker import rerank
from agent.rag.retrieval.retriever import retrieve
from agent.researcher.agent import ResearcherAgent, ResearchNotes
from agent.runtime import AgentOutputError, warnings
from agent.schemas import Evidence, Finding, ResearchPlan, ResearchRequest, ResearchTask, ReviewFeedback
from agent.writer.agent import ReportDraft, ReportSection

HIT = Evidence(chunk_id="real", evidence_id="E-real", source_id="paper", source="paper.pdf",
               locator="第 2 页", text="检索增强生成在生成答案前检索外部文档。")
TASK = ResearchTask(task_id="task_1", topic="RAG", questions=["什么是 RAG？"], queries=["RAG"])
NOTES = ResearchNotes(findings=[Finding(claim=HIT.text, evidence_ids=[HIT.evidence_id])], missing_information=[])


class ScriptedLLM:
    def __init__(self, *values):
        self.values, self.calls = list(values), []

    async def generate(self, *, response_type, validate=None, tools=None, **kwargs):
        self.calls.append(response_type.__name__)
        value = self.values.pop(0).model_copy(deep=True)
        if response_type is ResearchNotes:
            await tools.execute("researcher", "retrieve_knowledge", '{"query":"RAG"}')
        if validate:
            validate(value)
        return value


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def run_request(self, llm, request, loader=None):
        self.store = Mock()
        self.rag = SimpleNamespace(retrieve=AsyncMock(return_value=[HIT]))
        with patch("agent.orchestrator.LLMClient", return_value=llm), \
                patch("agent.orchestrator.VectorStore", return_value=self.store) as factory, \
                patch("agent.orchestrator.RAGPipeline", return_value=self.rag):
            report = await run_research(request, paper_importer=loader)
            self.store_factory_calls = factory.call_count
        return report

    async def test_auto_simple_question_skips_reviewer_and_writer(self):
        llm = ScriptedLLM(ResearchPlan(objective="解释 RAG", route="rag", reason="单一概念"), NOTES)
        report = await self.run_request(llm, ResearchRequest(question="什么是 RAG？"))
        self.assertEqual(llm.calls, ["ResearchPlan", "ResearchNotes"])
        self.assertEqual(report.route, "rag")
        self.assertEqual(report.status, "completed")
        self.assertIn("[E-real]", report.markdown)
        self.store.client.close.assert_called_once()

    async def test_explicit_quick_mode_bypasses_planner(self):
        llm = ScriptedLLM(NOTES)
        await self.run_request(llm, ResearchRequest(question="什么是 RAG？", mode="rag"))
        self.assertEqual(llm.calls, ["ResearchNotes"])
        self.rag.retrieve.assert_awaited_once()

    async def test_clarification_needs_no_database_or_web_download(self):
        loader = AsyncMock()
        llm = ScriptedLLM(ResearchPlan(objective="技术选型", route="clarify", clarification="你要比较哪两项技术？"))
        report = await self.run_request(llm, ResearchRequest(question="帮我比较一下", use_web=True), loader)
        self.assertEqual(report.status, "needs_clarification")
        self.assertEqual(self.store_factory_calls, 0)
        loader.assert_not_awaited()

    async def test_web_permission_does_not_trigger_a_fixed_download(self):
        loader = AsyncMock()
        llm = ScriptedLLM(NOTES)
        report = await self.run_request(llm, ResearchRequest(question="什么是检索增强生成？", mode="rag", use_web=True), loader)
        self.assertEqual(report.route, "rag")
        self.assertEqual(llm.calls, ["ResearchNotes"])
        loader.assert_not_awaited()
        self.assertEqual(report.tool_calls[0]["name"], "retrieve_knowledge")

    async def test_deep_route_preserves_all_four_roles(self):
        llm = ScriptedLLM(ResearchPlan(objective="解释 RAG", tasks=[TASK], outline=["原理"]), NOTES,
                          ReviewFeedback(decision="pass"),
                          ReportDraft(sections=[ReportSection(title="原理", findings=NOTES.findings)]))
        report = await self.run_request(llm, ResearchRequest(question="解释 RAG 并核对原理", mode="research"))
        self.assertEqual(llm.calls, ["ResearchPlan", "ResearchNotes", "ReviewFeedback", "ReportDraft"])
        self.assertEqual(report.status, "completed")

    async def test_review_retry_is_bounded_and_request_trace_is_reset(self):
        incomplete = NOTES.model_copy(update={"missing_information": ["缺少实验信息"]})
        review = ReviewFeedback(decision="research_again", retry_task_ids=["task_1"], missing_points=["task_1 缺少实验信息"])
        llm = ScriptedLLM(ResearchPlan(objective="研究 RAG", tasks=[TASK], outline=["实验"]),
                          incomplete, review, incomplete, review, ReportDraft(sections=[]))
        with Trace("research").capture() as trace:
            report = await self.run_request(llm, ResearchRequest(question="研究 RAG 的实验结果", use_web=True),
                                            AsyncMock(side_effect=RuntimeError("private URL")))
        roles = [s for s in trace.steps if s["kind"] == "agent"]
        self.assertEqual([s["name"] for s in roles],
                         ["planner", "researcher", "reviewer", "researcher", "reviewer", "writer"])
        self.assertEqual([s["retry"] for s in roles if s["name"] == "researcher"], [0, 1])
        self.assertEqual(trace.route, "research")
        self.assertEqual(llm.calls.count("ResearchNotes"), 2)
        self.assertEqual(report.status, "insufficient_evidence")
        self.assertEqual(len(report.tool_calls), 2)
        self.assertEqual(report.warnings, [])
        self.assertIsNone(warnings.get())


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        config = patch.dict(os.environ, {
            "LLM_API_KEY": "unit-test", "LLM_BASE_URL": "https://test", "LLM_MODEL": "test",
            "RERANK_API_KEY": "unit-test", "RERANK_BASE_URL": "https://test", "RERANK_MODEL": "test",
        })
        config.start()
        self.addCleanup(config.stop)

    def completion(self, text, finish="stop"):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)])

    def tool_completion(self):
        return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 0, "model": "test",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "tool_calls": [{"id": "call-1", "type": "function", "function": {
                    "name": "retrieve_knowledge", "arguments": '{"query":"RAG"}'}}]}}]})

    async def test_bad_citation_is_corrected_once_without_retrieving_again(self):
        bad = NOTES.model_copy(deep=True)
        bad.findings[0].evidence_ids = ["E-invented"]
        with patch("agent.llm.AsyncOpenAI") as sdk:
            client = sdk.return_value.__aenter__.return_value
            client.chat.completions.create.side_effect = [self.tool_completion(), self.completion(bad.model_dump_json()), self.completion(NOTES.model_dump_json())]
            rag = SimpleNamespace(retrieve=AsyncMock(return_value=[HIT]))
            result = await ResearcherAgent(LLMClient(), rag).run(TASK)
        self.assertEqual(result.findings[0].evidence_ids, ["E-real"])
        self.assertEqual(client.chat.completions.create.await_count, 3)
        rag.retrieve.assert_awaited_once()

    async def test_repeated_invalid_json_stops_after_one_correction(self):
        with patch("agent.llm.AsyncOpenAI") as sdk:
            client = sdk.return_value.__aenter__.return_value
            client.chat.completions.create.return_value = self.completion("{incomplete")
            with self.assertRaises(AgentOutputError):
                await LLMClient().generate(system="test", user="test", response_type=ResearchNotes)
            self.assertEqual(client.chat.completions.create.await_count, 2)

    async def test_empty_candidate_response_uses_the_same_bounded_correction(self):
        with patch("agent.llm.AsyncOpenAI") as sdk:
            client = sdk.return_value.__aenter__.return_value
            client.chat.completions.create.side_effect = [SimpleNamespace(choices=[]), self.completion(NOTES.model_dump_json())]
            result = await LLMClient().generate(system="test", user="test", response_type=ResearchNotes)
        self.assertEqual(result, NOTES)
        self.assertEqual(client.chat.completions.create.await_count, 2)

    async def test_rerank_timeout_keeps_vector_order_and_records_warning(self):
        token = warnings.set([])
        try:
            with patch("agent.rag.reranking.reranker._rerank", side_effect=APITimeoutError(request=httpx.Request("POST", "https://test"))):
                self.assertEqual(await rerank("RAG", [HIT], 1), [HIT])
            self.assertEqual(len(warnings.get()), 1)
        finally:
            warnings.reset(token)

    async def test_invalid_rerank_indices_fall_back(self):
        with patch("agent.rag.reranking.reranker.AsyncOpenAI") as sdk:
            sdk.return_value.__aenter__.return_value.post.return_value = {"results": [{"index": -1}]}
            self.assertEqual(await rerank("RAG", [HIT], 1), [HIT])

    async def test_empty_knowledge_base_does_not_call_embedding(self):
        store, embedder = Mock(), AsyncMock()
        store.client.has_collection.return_value = False
        self.assertEqual(await retrieve("RAG", embedder, store), [])
        embedder.embed.assert_not_awaited()
        store.client.search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
