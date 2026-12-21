import asyncio
from copy import deepcopy
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from openai.types.chat import ChatCompletion

from agent.llm import LLMClient
from agent.researcher.agent import ResearcherAgent, ResearchNotes
from agent.runtime import ToolLoopError, tool_calls, warnings
from agent.tools.papers import Paper
from agent.tools.registry import Arguments, ToolRegistry, build_tools
from test_routing_recovery import HIT, NOTES, TASK


def reply(*calls, content=None):
    return ChatCompletion.model_validate({"id": "test", "object": "chat.completion", "created": 0, "model": "test",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": {
            "role": "assistant", "content": content,
            "tool_calls": [{"id": f"call-{i}", "type": "function", "function": {
                "name": name, "arguments": json.dumps(args)}} for i, (name, args) in enumerate(calls)] or None}}]})


class ToolCallingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        config = patch.dict(os.environ, {"LLM_API_KEY": "test", "LLM_BASE_URL": "https://default.example/v1", "LLM_MODEL": "default"})
        config.start()
        self.addCleanup(config.stop)
        for role in ("PLANNER", "RESEARCHER", "REVIEWER", "WRITER"):
            for field in ("API_KEY", "BASE_URL", "MODEL"):
                key = role + "_" + field
                original = os.environ.pop(key, None)
                if original is not None:
                    self.addCleanup(os.environ.__setitem__, key, original)

    async def test_each_role_uses_its_own_model_and_provider_or_default(self):
        with patch.dict(os.environ, {"PLANNER_MODEL": "fast", "RESEARCHER_MODEL": "research",
                                    "REVIEWER_MODEL": "review", "WRITER_MODEL": "writer",
                                    "RESEARCHER_BASE_URL": "https://research.example/v1", "RESEARCHER_API_KEY": "role-key"}), \
                patch("agent.llm.AsyncOpenAI") as sdk:
            client = sdk.return_value.__aenter__.return_value
            client.chat.completions.create.return_value = reply(content=NOTES.model_dump_json())
            for role, model in (("planner", "fast"), ("researcher", "research"), ("reviewer", "review"), ("writer", "writer")):
                await LLMClient().generate(role=role, system="test", user="test", response_type=ResearchNotes)
                self.assertEqual(client.chat.completions.create.call_args.kwargs["model"], model)
                self.assertEqual(sdk.call_args.kwargs["base_url"], "https://research.example/v1" if role == "researcher" else "https://default.example/v1")
                self.assertEqual(sdk.call_args.kwargs["api_key"], "role-key" if role == "researcher" else "test")
            self.assertNotIn("role-key", str(client.chat.completions.create.call_args))
        with patch("agent.llm.AsyncOpenAI") as sdk:
            sdk.return_value.__aenter__.return_value.chat.completions.create.return_value = reply(content=NOTES.model_dump_json())
            await LLMClient().generate(role="planner", system="test", user="test", response_type=ResearchNotes)
            self.assertEqual(sdk.return_value.__aenter__.return_value.chat.completions.create.call_args.kwargs["model"], "default")

    async def test_model_selects_query_and_receives_real_tool_result(self):
        rag = SimpleNamespace(retrieve=AsyncMock(return_value=[HIT]))
        seen = []
        responses = iter([reply(("retrieve_knowledge", {"query": "模型自己选出的查询词", "top_k": 2})), reply(content=NOTES.model_dump_json())])
        async def create(**kwargs):
            seen.append(deepcopy(kwargs))
            return next(responses)
        with patch("agent.llm.AsyncOpenAI") as sdk:
            sdk.return_value.__aenter__.return_value.chat.completions.create.side_effect = create
            result = await ResearcherAgent(LLMClient(), rag).run(TASK)
        rag.retrieve.assert_awaited_once_with("模型自己选出的查询词", top_k=2)
        self.assertEqual(result.evidence, [HIT])
        self.assertIn("retrieve_knowledge", [t["function"]["name"] for t in seen[0]["tools"]])
        returned = next(m for m in seen[1]["messages"] if m["role"] == "tool")
        self.assertEqual(json.loads(returned["content"])["evidence"][0]["evidence_id"], HIT.evidence_id)

    async def test_unknown_tools_bad_arguments_and_role_restrictions_do_not_execute(self):
        rag = SimpleNamespace(retrieve=AsyncMock(return_value=[HIT]))
        tools = build_tools(rag=rag)
        for role, name, args in (("writer", "retrieve_knowledge", '{"query":"x"}'),
                                 ("researcher", "shell", '{}'), ("researcher", "retrieve_knowledge", '{bad'),
                                 ("researcher", "retrieve_knowledge", '{"query":"x","path":".env"}'),
                                 ("researcher", "retrieve_knowledge", '{"query":"x","top_k":100}')):
            self.assertIn("error", await tools.execute(role, name, args))
        rag.retrieve.assert_not_awaited()
        self.assertNotIn("search_papers", [t["function"]["name"] for t in tools.schemas("researcher")])

    async def test_common_and_evidence_tools_are_shared_without_file_access(self):
        tools = build_tools(evidence={HIT.evidence_id: HIT})
        for role in ("planner", "researcher", "reviewer", "writer"):
            self.assertIn("utc_time", await tools.execute(role, "get_current_time", "{}"))
            self.assertEqual((await tools.execute(role, "read_evidence", '{"evidence_id":"E-real"}'))["text"], HIT.text)
        self.assertIn("error", await tools.execute("writer", "read_evidence", '{"evidence_id":".env"}'))

    async def test_batch_calls_cannot_bypass_budget_and_final_turn_disables_tools(self):
        handler = AsyncMock(return_value={"ok": True})
        tools = ToolRegistry()
        tools.register("ping", "test", Arguments, handler)
        with patch("agent.llm.AsyncOpenAI") as sdk:
            client = sdk.return_value.__aenter__.return_value
            client.chat.completions.create.side_effect = [reply(*[("ping", {})] * 6), reply(content=NOTES.model_dump_json())]
            with self.assertLogs("techscout", level="WARNING"):
                await LLMClient().generate(system="test", user="test", tools=tools, response_type=ResearchNotes)
        self.assertEqual(handler.await_count, 4)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["tool_choice"], "none")

    async def test_model_ignoring_stop_is_bounded(self):
        tools = ToolRegistry()
        handler = AsyncMock(return_value={"ok": True})
        tools.register("ping", "test", Arguments, handler)
        with patch("agent.llm.AsyncOpenAI") as sdk, self.assertLogs("techscout", level="WARNING"):
            client = sdk.return_value.__aenter__.return_value
            client.chat.completions.create.return_value = reply(("ping", {}))
            with self.assertRaises(ToolLoopError):
                await LLMClient().generate(system="test", user="test", tools=tools, response_type=ResearchNotes)
        self.assertEqual(handler.await_count, 4)
        self.assertEqual(client.chat.completions.create.await_count, 6)

    async def test_tool_failure_is_reported_without_private_exception_body(self):
        tools = ToolRegistry()
        tools.register("broken", "test", Arguments, AsyncMock(side_effect=RuntimeError("private-key")))
        with self.assertLogs("techscout", level="WARNING"):
            result = await tools.execute("researcher", "broken", "{}")
        self.assertIn("error", result)
        self.assertNotIn("private", str(result))

    async def test_search_choose_import_retrieve_chain_and_shared_paper_quota(self):
        paper = Paper(paper_id="2005.11401v4", title="RAG", authors=["A"], summary="abstract", published="2020")
        rag = SimpleNamespace(retrieve=AsyncMock(return_value=[HIT]))
        importer = AsyncMock(return_value={"document": {"status": "indexed", "chunk_count": 3}, "duplicate": False})
        budget = {"remaining": 1, "lock": asyncio.Lock()}
        tools = build_tools(rag=rag, use_web=True, paper_importer=importer, paper_budget=budget)
        self.assertIn("error", await tools.execute("researcher", "import_paper", '{"paper_id":"2005.11401v4"}'))
        with patch("agent.tools.registry.search_papers", AsyncMock(return_value=[paper])):
            await tools.execute("researcher", "search_papers", '{"query":"RAG"}')
            self.assertFalse(tools.knowledge.evidence)
            await tools.execute("researcher", "import_paper", '{"paper_id":"2005.11401v4"}')
            await tools.execute("researcher", "retrieve_knowledge", '{"query":"RAG"}')
            other = build_tools(rag=rag, use_web=True, paper_importer=importer, paper_budget=budget)
            await other.execute("researcher", "search_papers", '{"query":"RAG"}')
            self.assertIn("error", await other.execute("researcher", "import_paper", '{"paper_id":"2005.11401v4"}'))
        importer.assert_awaited_once_with(paper.paper_id)
        self.assertEqual(list(tools.knowledge.evidence), [HIT.evidence_id])

    async def test_model_can_choose_the_second_paper_instead_of_a_fixed_first_result(self):
        first = Paper(paper_id="2005.11401v4", title="First", authors=[], summary="abstract", published="2020")
        selected = first.model_copy(update={"paper_id": "2005.11401v3", "title": "Selected"})
        importer = AsyncMock(return_value={"document": {"status": "indexed"}, "duplicate": False})
        rag = SimpleNamespace(retrieve=AsyncMock(return_value=[HIT]))
        with patch("agent.tools.registry.search_papers", AsyncMock(return_value=[first, selected])), \
                patch("agent.llm.AsyncOpenAI") as sdk:
            sdk.return_value.__aenter__.return_value.chat.completions.create.side_effect = [
                reply(("search_papers", {"query": "RAG"})),
                reply(("import_paper", {"paper_id": selected.paper_id})),
                reply(("retrieve_knowledge", {"query": "RAG"})), reply(content=NOTES.model_dump_json()),
            ]
            result = await ResearcherAgent(LLMClient(), rag, use_web=True, paper_importer=importer).run(TASK)
        importer.assert_awaited_once_with(selected.paper_id)
        self.assertEqual(result.evidence, [HIT])

    async def test_parallel_tasks_cannot_each_import_a_paper(self):
        paper = Paper(paper_id="2005.11401v4", title="RAG", authors=[], summary="abstract", published="2020")
        importer = AsyncMock(return_value={"document": {"status": "indexed"}, "duplicate": False})
        budget = {"remaining": 1, "lock": asyncio.Lock()}
        registries = [build_tools(use_web=True, paper_importer=importer, paper_budget=budget) for _ in range(2)]
        with patch("agent.tools.registry.search_papers", AsyncMock(return_value=[paper])):
            for registry in registries:
                await registry.execute("researcher", "search_papers", '{"query":"RAG"}')
            results = await asyncio.gather(*(registry.execute("researcher", "import_paper", '{"paper_id":"2005.11401v4"}') for registry in registries))
        importer.assert_awaited_once()
        self.assertEqual(sum("error" in result for result in results), 1)
