import unittest
from unittest.mock import AsyncMock, patch

import httpx
from openai import APITimeoutError

from agent.runtime import AgentOutputError
from agent.schemas import ResearchReport
from private_api import PrivateApiCase


class BackendTests(PrivateApiCase):
    async def asyncSetUp(self):
        research_patch = patch("backend.services.run_research", new_callable=AsyncMock)
        self.research = research_patch.start()
        self.addCleanup(research_patch.stop)
        self.research.side_effect = AssertionError("接口测试必须提供模拟研究结果")
        await super().asyncSetUp()
        self.research_path = await self.create_chat() + "/research"

    async def test_health(self):
        response = await self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    async def test_homepage_and_assets_are_available(self):
        response = await self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("TechScout", response.text)
        for filename in ("styles.css", "app.js", "login.html", "login.css", "auth.js",
                         "observatory.svg", "api.js", "preferences.js", "knowledge.js",
                         "traces.css", "traces.js"):
            with self.subTest(filename=filename):
                asset = await self.client.get(f"/static/{filename}")
                self.assertEqual(asset.status_code, 200)
                self.assertTrue(asset.content)

    async def test_frontend_revalidates_cached_assets(self):
        home = await self.client.get("/")
        self.assertEqual(home.headers["cache-control"], "no-cache")
        for filename in ("styles.css", "app.js", "knowledge.js"):
            self.assertIn(f"/static/{filename}?v=2", home.text)
        for filename in ("app.js?v=2", "api.js", "login.html", "styles.css?v=2"):
            path = "/static/" + filename
            asset = await self.client.get(path)
            self.assertEqual(asset.headers["cache-control"], "no-cache")
            cached = await self.client.get(path, headers={"If-None-Match": asset.headers["etag"]})
            self.assertEqual(cached.status_code, 304)
            self.assertEqual(cached.headers["cache-control"], "no-cache")

    async def test_static_route_cannot_expose_private_files(self):
        for path in (
            "/static/.env",
            "/static/%2e%2e/.env",
            "/static/%2e%2e%2f%2e%2e%2f.env",
            "/static/%2e%2e%2fmain.py",
        ):
            with self.subTest(path=path):
                response = await self.client.get(path)
                self.assertEqual(response.status_code, 404)

    async def test_blank_question_is_rejected(self):
        response = await self.client.post(self.research_path, json={"question": "   "})
        self.assertEqual(response.status_code, 422)
        self.research.assert_not_awaited()

    async def test_research_returns_report_and_passes_parameters(self):
        report = ResearchReport(
            question="耗时任务如何处理？",
            status="insufficient_evidence",
            markdown="# 研究报告\n\n当前资料未说明重试策略。",
            limitations=["缺少重试策略"],
        )
        self.research.side_effect = None
        self.research.return_value = report
        response = await self.client.post(self.research_path, json={
            "question": report.question,
            "max_subtasks": 2,
            "max_review_rounds": 0,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), report.model_dump())
        self.research.assert_awaited_once()
        request = self.research.await_args.args[0]
        self.assertEqual(request._user_id, 1)
        self.assertEqual(self.research.await_args.kwargs["paper_importer"].keywords, {"user_id": 1})
        self.assertEqual(request.max_subtasks, 2)
        self.assertEqual(request.max_review_rounds, 0)

    async def test_clarification_report_is_a_successful_response(self):
        self.research.side_effect = None
        self.research.return_value = ResearchReport(question="比较一下", status="needs_clarification",
                                                    route="clarify", markdown="你想比较哪些技术？")
        response = await self.client.post(self.research_path, json={"question": "比较一下", "mode": "auto"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["route"], "clarify")

    async def test_execution_errors_are_sanitized_including_task_groups(self):
        cases = [(APITimeoutError(request=httpx.Request("POST", "https://private")), 504),
                 (AgentOutputError("private generated text"), 502),
                 (ExceptionGroup("private group", [AgentOutputError("private")]), 502),
                 (RuntimeError("private upstream body"), 500)]
        for error, status in cases:
            with self.subTest(status=status), self.assertLogs("techscout", level="ERROR"):
                self.research.side_effect = error
                response = await self.client.post(self.research_path, json={"question": "解释一下 RAG"})
                self.assertEqual(response.status_code, status)
                self.assertNotIn("private", response.text)

    async def test_unsupported_feature_returns_501(self):
        self.research.side_effect = NotImplementedError("当前版本只支持本地知识库")
        response = await self.client.post(self.research_path, json={"question": "比较两种技术方案"})
        self.assertEqual(response.status_code, 501)
        self.assertEqual(response.json()["detail"]["code"], "AGENT_NOT_IMPLEMENTED")

    async def test_api_documents_both_routes(self):
        response = await self.client.get("/openapi.json")
        paths = response.json()["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/api/chats/{conversation_id}/research", paths)

    async def test_execution_limits_are_validated(self):
        for limits in ({"max_subtasks": 6}, {"max_review_rounds": 3}):
            with self.subTest(limits=limits):
                response = await self.client.post(
                    self.research_path, json={"question": "比较技术方案", **limits}
                )
                self.assertEqual(response.status_code, 422)
        self.research.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
