"""OpenAlex 期刊检索与私人导入，所有出站请求使用模拟响应。"""
import os
from unittest.mock import AsyncMock, patch

import httpx

from agent.tools import papers
from agent.tools.registry import build_tools
from backend.router import knowledge
from private_api import PrivateApiCase


WORK = {
    "id": "https://openalex.org/W1234", "title": "Evidence Retrieval", "type": "article",
    "primary_location": {"source": {"type": "journal", "display_name": "Test Journal"}},
    "publication_date": "2025-03-05", "authorships": [{"author": {"display_name": "Test Author"}}],
    "abstract_inverted_index": {"evidence": [1, 3], "Find": [0], "and": [2]},
    "locations": [{"is_oa": True, "pdf_url": "https://jmlr.org/papers/test.pdf", "version": "publishedVersion"}],
}
CLOSED = {**WORK, "id": "https://openalex.org/W5678", "locations": [], "abstract_inverted_index": None}
BASE = "/api/knowledge/papers"


class OpenAlexTests(PrivateApiCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.requests = []
        self.enterContext(patch.dict(os.environ, {"OPENALEX_API_KEY": "test-key"}))
        self.enterContext(patch.object(papers, "new_client", lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(self.handle))))
        self.ingest = self.enterContext(patch.object(knowledge, "ingest_document", return_value=3))

    def handle(self, request):
        self.requests.append(request)
        if request.url.host == "api.openalex.org":
            self.assertEqual(request.url.params["api_key"], "test-key")
            if request.url.path == "/works":
                return httpx.Response(200, json={"results": [CLOSED, WORK]})
            if request.url.path == "/works/W5678":
                return httpx.Response(200, json=CLOSED)
            self.assertEqual(request.url.path, "/works/W1234")
            return httpx.Response(200, json=WORK)
        self.assertEqual(str(request.url), "https://jmlr.org/papers/test.pdf")
        return httpx.Response(200, content=b"%PDF-1.7\nexample")

    async def test_default_search_preserves_contract_and_limits_sources(self):
        result = await self.client.get(BASE + "/search", params={"query": "evidence"})
        self.assertEqual(result.status_code, 200, result.text)
        params = self.requests[0].url.params
        self.assertEqual(params["search"], "evidence")
        self.assertIn("primary_location.source.type:journal", params["filter"])
        self.assertIn("is_retracted:false", params["filter"])
        self.assertEqual(result.json()["importable_ids"], ["W1234"])
        closed, paper = result.json()["papers"]
        self.assertEqual(closed["summary"], "")
        self.assertEqual(paper, dict(paper_id="W1234", title="Evidence Retrieval", authors=["Test Author"],
                                    summary="Find evidence and evidence", published="2025-03-05",
                                    journal="Test Journal", page_url="https://openalex.org/W1234"))
        self.assertNotIn("pdf_url", result.text)
        self.assertEqual((await self.client.get(BASE + "/search?query=x&source=other")).status_code, 422)
        self.assertEqual(len(self.requests), 1)

    async def test_private_import_rechecks_id_and_deduplicates(self):
        body = {"paper_id": "w1234", "pdf_url": "http://localhost/private"}
        response = await self.client.post(BASE + "/me/import", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        doc = response.json()["document"]
        self.assertEqual(doc["name"], "openalex-W1234.pdf")
        self.assertEqual(doc["paper"]["journal"], "Test Journal")
        self.assertEqual(self.ingest.call_args.kwargs["user_id"], 1)
        again = await self.client.post(BASE + "/me/import", json=body)
        self.assertTrue(again.json()["duplicate"])
        self.ingest.assert_called_once()
        self.assertEqual(sum(r.url.host == "jmlr.org" for r in self.requests), 1)

    async def test_agent_only_selects_available_paper(self):
        importer = AsyncMock(return_value={"duplicate": False, "document": {}})
        tools = build_tools(use_web=True, paper_importer=importer)
        result = await tools.execute("researcher", "search_papers", '{"query":"evidence"}')
        self.assertEqual(result["importable_ids"], ["W1234"])
        rejected = await tools.execute("researcher", "import_paper", '{"paper_id":"W5678"}')
        self.assertIn("error", rejected)
        await tools.execute("researcher", "import_paper", '{"paper_id":"W1234"}')
        importer.assert_awaited_once_with("W1234")

    async def test_closed_paper_never_downloads(self):
        result = await self.client.post(BASE + "/me/import", json={"paper_id": "W5678"})
        self.assertIn("手动上传", result.text)
        self.assertEqual(len(self.requests), 1)
        self.ingest.assert_not_called()

    async def test_metadata_and_redirect_checks(self):
        links = {}
        invalid = [{**WORK, "is_retracted": True}, {**WORK, "type": "preprint"},
                   {**WORK, "primary_location": None}, {**WORK, "type": "editorial"}]
        self.assertEqual(papers.journal_papers(invalid, links), [])
        for url in ("http://127.0.0.1/", "https://jmlr.org.evil.example/", "https://user@jmlr.org/"):
            papers.journal_papers([{**WORK, "locations": [{"is_oa": True, "pdf_url": url}]}], links)
        self.assertFalse(links)
        papers.journal_papers([WORK], links)
        with patch.object(self, "handle", return_value=httpx.Response(302, headers={"location": "http://localhost"})) as http:
            with self.assertRaises(papers.PaperError):
                await papers.download_pdf("W1234", pdf_links=links)
            http.assert_called_once()

    async def test_quota_error_has_actionable_message_without_key(self):
        with patch.object(self, "handle", return_value=httpx.Response(429, text="test-key")):
            response = await self.client.get(BASE + "/search?query=test")
        self.assertEqual(response.status_code, 503)
        self.assertIn("OPENALEX_API_KEY", response.text)
        self.assertNotIn("test-key", response.text)
