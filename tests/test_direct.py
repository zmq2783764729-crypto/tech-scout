import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx
from openai.types.chat import ChatCompletion

from agent.direct import DirectAnswer, answer_direct
from agent.llm import LLMClient
from agent.orchestrator import build_graph, run_research
from agent.schemas import ResearchPlan, ResearchRequest
from agent.tools.common import get_current_time
from agent.tools.registry import build_tools
from backend.main import create_app
from test_routing_recovery import ScriptedLLM


def reply(content=None, *, tool=False):
    return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 0, "model": "test",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": {
            "role": "assistant", "content": content, "tool_calls": [{"id": "clock-1", "type": "function",
            "function": {"name": "get_current_time", "arguments": "{}"}}] if tool else None}}]})


class DirectRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_auto_direct_does_not_open_database_or_call_research_agents(self):
        plan = ResearchPlan(objective="问候", route="direct", reason="普通问候")
        llm = ScriptedLLM(plan, DirectAnswer(answer="你好，有什么想了解的？"))
        importer = AsyncMock()
        with patch("agent.orchestrator.LLMClient", return_value=llm), \
                patch("agent.orchestrator.VectorStore") as store, \
                patch("agent.orchestrator.build_graph") as graph:
            report = await run_research(ResearchRequest(question="你好", use_web=True), importer)
        self.assertEqual(report.route, "direct")
        self.assertEqual(report.route_reason, "普通问候")
        self.assertEqual(report.evidence, [])
        self.assertEqual(llm.calls, ["ResearchPlan", "DirectAnswer"])
        store.assert_not_called()
        graph.assert_not_called()
        importer.assert_not_awaited()

    async def test_explicit_direct_bypasses_planner_and_supports_short_questions(self):
        llm = ScriptedLLM(DirectAnswer(answer="你好！"))
        with patch("agent.orchestrator.LLMClient", return_value=llm), patch("agent.orchestrator.VectorStore") as store:
            report = await run_research(ResearchRequest(question="你好", mode="direct"))
        self.assertEqual(llm.calls, ["DirectAnswer"])
        self.assertEqual(report.status, "completed")
        store.assert_not_called()

    async def test_direct_graph_branch_does_not_retrieve(self):
        rag = SimpleNamespace(retrieve=AsyncMock())
        graph = build_graph(ResearchRequest(question="你好"), ScriptedLLM(DirectAnswer(answer="你好！")), rag,
                            plan=ResearchPlan(objective="问候", route="direct"))
        state = await graph.ainvoke({"results": {}, "retry_round": 0})
        self.assertEqual(state["report"].route, "direct")
        rag.retrieve.assert_not_awaited()

    async def test_direct_can_clarify_or_report_an_unavailable_live_service(self):
        for status in ("needs_clarification", "insufficient_evidence"):
            with self.subTest(status=status):
                draft = DirectAnswer(answer="请提供城市；当前未接入实时天气服务。", status=status, limitations=["缺少天气接口"])
                report = await answer_direct(ResearchRequest(question="天气怎么样"), ScriptedLLM(draft))
                self.assertEqual(report.status, status)
                self.assertEqual(report.limitations, ["缺少天气接口"])
                self.assertEqual(report.evidence, [])

    async def test_direct_registry_exposes_only_available_general_tools(self):
        tools = build_tools()
        self.assertEqual([item["function"]["name"] for item in tools.schemas("direct")], ["get_current_time"])
        for name in ("retrieve_knowledge", "search_papers", "import_paper", "read_evidence"):
            self.assertIn("error", await tools.execute("direct", name, "{}"))

    async def test_time_tool_returns_the_same_instant_in_utc_and_beijing(self):
        from datetime import datetime, timedelta
        result = await get_current_time()
        utc = datetime.fromisoformat(result["utc_time"])
        beijing = datetime.fromisoformat(result["beijing_time"])
        self.assertEqual(utc, beijing)
        self.assertEqual(beijing.utcoffset(), timedelta(hours=8))


class DirectAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_time_question_uses_tool_round_trip_and_returns_without_milvus(self):
        config = {"LLM_API_KEY": "test", "LLM_BASE_URL": "https://test", "LLM_MODEL": "default",
                  "DIRECT_API_KEY": "direct-key", "DIRECT_BASE_URL": "https://direct.example/v1", "DIRECT_MODEL": "direct-model"}
        plan = ResearchPlan(objective="查询当前时间", route="direct", reason="需要时间工具")
        clock = {"utc_time": "2026-12-21T02:00:00+00:00", "beijing_time": "2026-12-21T10:00:00+08:00"}
        draft = DirectAnswer(answer="现在是北京时间 10:00（UTC+08:00）。")
        observed = []
        responses = iter([reply(plan.model_dump_json()), reply(tool=True), reply(draft.model_dump_json())])

        async def complete(**kwargs):
            from copy import deepcopy
            observed.append(deepcopy(kwargs))
            return next(responses)

        with patch.dict(os.environ, config), patch("agent.llm.AsyncOpenAI") as sdk, \
                patch("agent.tools.registry.get_current_time", AsyncMock(return_value=clock)), \
                patch("agent.orchestrator.VectorStore", side_effect=AssertionError("不得打开 Milvus")):
            sdk.return_value.__aenter__.return_value.chat.completions.create.side_effect = complete
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://test") as client:
                response = await client.post("/api/research", json={"question": "现在几点了？"})
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["route"], "direct")
        self.assertEqual(data["evidence"], [])
        self.assertEqual(data["tool_calls"], [{"role": "direct", "name": "get_current_time", "success": True}])
        self.assertEqual(observed[-1]["model"], "direct-model")
        result = next(m for m in observed[-1]["messages"] if m["role"] == "tool")
        self.assertEqual(json.loads(result["content"]), clock)


if __name__ == "__main__":
    unittest.main()
