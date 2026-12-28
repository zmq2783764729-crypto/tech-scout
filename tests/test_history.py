from unittest.mock import AsyncMock, patch

from sqlalchemy.exc import SQLAlchemyError

from agent.rag.storage.vector_store import VectorStore
from agent.schemas import ResearchReport, ResearchRequest
from backend.services import ResearchService
from private_api import PrivateApiCase


class HistoryTests(PrivateApiCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.run_agent = self.enterContext(patch("backend.services.run_research", new_callable=AsyncMock))
        self.run_agent.return_value = ResearchReport(
            question="论文实验", status="completed", markdown="见 [E-1]",
            evidence=[dict(chunk_id="1", evidence_id="E-1", text="原文", source="a.pdf",
                           source_id="pdf-a", locator="PDF页 3")])

    async def test_resume_separate_conversations_after_reconnect(self):
        chat = await self.create_chat()
        first = await self.client.post(chat + "/research", json={"question": "第一轮"})
        self.assertEqual(first.json()["evidence"][0]["locator"], "PDF页 3")
        # 这里只验证历史恢复，避免测试运行时依赖下载分词词表。
        with patch("backend.memory.token_counter.count_tokens", side_effect=len):
            second = await self.client.post(chat + "/research", json={"question": "第二轮"})
        self.assertEqual(second.status_code, 200)
        self.assertIn("第一轮", self.run_agent.await_args.args[0]._history)
        await self.create_chat()
        self.engine.dispose()
        reopened = await self.connect(1)
        self.assertEqual(len((await reopened.get("/api/chats")).json()), 2)
        rows = (await reopened.get(chat + "/messages")).json()
        self.assertEqual([r["content"] for r in rows], ["第一轮", "见 [E-1]", "第二轮", "见 [E-1]"])

    async def test_another_user_cannot_read_or_append(self):
        chat = await self.create_chat()
        other = await self.connect(2)
        self.assertEqual((await other.get("/api/chats")).json(), [])
        self.assertEqual((await other.get(chat + "/messages")).status_code, 404)
        result = await other.post(chat + "/research", json={"question": "test"})
        self.assertEqual(result.status_code, 404)
        self.run_agent.assert_not_awaited()

    async def test_history_write_failure_still_returns_answer(self):
        chat = await self.create_chat()
        with patch("backend.router.conversation.save_chat_turn", side_effect=SQLAlchemyError("private")):
            result = await self.client.post(chat + "/research", json={"question": "论文"})
        self.assertEqual(result.status_code, 200)
        self.assertTrue(result.json()["warnings"])
        self.assertNotIn("private", result.text)
        self.assertEqual((await self.client.get(chat + "/messages")).json(), [])

    async def test_old_public_paths_are_removed(self):
        paths = self.app.openapi()["paths"]
        anon = await self.connect()
        for method, path in [
            ("GET", "/api/knowledge/documents"), ("POST", "/api/knowledge/import"),
            ("POST", "/api/knowledge/papers/import"), ("POST", "/api/research"),
            ("GET", "/api/conversations"), ("POST", "/api/conversations/turns"),
            ("GET", "/api/conversations/00000000-0000-0000-0000-000000000001"),
        ]:
            with self.subTest(path=path):
                self.assertNotIn(path, paths)
                for client in (anon, self.client):
                    response = await client.request(method, path, json={"question": "test"})
                    self.assertEqual(response.status_code, 404)
        self.run_agent.assert_not_awaited()

    async def test_private_routes_require_login(self):
        anon = await self.connect()
        chat = await self.create_chat()
        for method, path in [
            ("GET", "/api/knowledge/me/documents"),
            ("POST", "/api/knowledge/me/import?filename=notes.md"),
            ("POST", "/api/knowledge/papers/me/import"),
            ("GET", "/api/knowledge/papers/search?query=RAG"),
            ("GET", "/api/chats"), ("POST", chat + "/research"),
        ]:
            with self.subTest(path=path):
                response = await anon.request(method, path, json={"question": "test", "paper_id": "2005.11401"})
                self.assertEqual(response.status_code, 401)
        self.run_agent.assert_not_awaited()

    async def test_no_implicit_shared_store_or_research(self):
        with self.assertRaises(ValueError):
            await ResearchService().run(ResearchRequest(question="test"))
        with patch("agent.rag.storage.vector_store.MilvusClient") as client:
            for uid in [None, 0, True, -1]:
                with self.assertRaises(ValueError):
                    VectorStore(user_id=uid)
            client.assert_not_called()
            self.assertEqual(VectorStore(user_id=1).search_filter, "user_id == 1")
            evaluation = VectorStore(evaluation=True)
            with self.assertRaises(ValueError):
                evaluation.upsert([object()], [[0.0]])
            client.return_value.upsert.assert_not_called()
        self.run_agent.assert_not_awaited()
