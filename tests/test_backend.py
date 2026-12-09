import unittest

import httpx

from backend.main import create_app


class BackendSkeletonTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_health(self):
        response = await self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    async def test_blank_question_is_rejected(self):
        response = await self.client.post("/api/research", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

    async def test_valid_request_reports_unimplemented_agent(self):
        response = await self.client.post("/api/research", json={"question": "比较两种技术方案"})
        self.assertEqual(response.status_code, 501)
        self.assertEqual(response.json()["detail"]["code"], "AGENT_NOT_IMPLEMENTED")

    async def test_api_documents_both_routes(self):
        response = await self.client.get("/openapi.json")
        paths = response.json()["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/api/research", paths)

    async def test_execution_limits_are_validated(self):
        for limits in ({"max_subtasks": 6}, {"max_review_rounds": 3}):
            with self.subTest(limits=limits):
                response = await self.client.post(
                    "/api/research", json={"question": "比较技术方案", **limits}
                )
                self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
