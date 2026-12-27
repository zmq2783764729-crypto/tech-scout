from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from agent.tools import papers
from backend.router import knowledge
from backend.main import create_app

FEED = b'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2005.11401v4</id><title>Retrieval Augmented\n Generation</title>
<summary>Uses retrieved documents.</summary><published>2020-05-22T00:00:00Z</published>
<author><name>Test Author</name></author></entry></feed>'''
PAPER = papers.Paper(paper_id="2005.11401v4", title="Retrieval Augmented Generation",
                     authors=["Test Author"], summary="Uses documents", published="2020-05-22")


@asynccontextmanager
async def no_wait():
    yield


class PaperToolTests(unittest.IsolatedAsyncioTestCase):
    def fake_network(self, handler):
        factory = patch.object(papers, "new_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        factory.start()
        self.addCleanup(factory.stop)
        slot = patch.object(papers, "request_slot", no_wait)
        slot.start()
        self.addCleanup(slot.stop)

    async def test_search_parses_versioned_metadata_and_builds_official_link(self):
        def handler(request):
            self.assertEqual(request.url.params["id_list"], "2005.11401")
            return httpx.Response(200, content=FEED)
        self.fake_network(handler)
        result = await papers.search_papers("2005.11401", 1)
        self.assertEqual(result[0].paper_id, "2005.11401v4")
        self.assertEqual(result[0].title, "Retrieval Augmented Generation")
        self.assertEqual(result[0].page_url, "https://arxiv.org/abs/2005.11401v4")

    async def test_search_error_is_sanitized(self):
        self.fake_network(lambda request: httpx.Response(503, text="private upstream response"))
        with self.assertRaises(papers.PaperError) as caught:
            await papers.search_papers("RAG")
        self.assertNotIn("private", str(caught.exception))

    async def test_pdf_download_follows_only_official_pdf_redirects(self):
        calls = []
        def handler(request):
            calls.append(request.url.host)
            if len(calls) == 1:
                return httpx.Response(302, headers={"location": "https://export.arxiv.org/pdf/2005.11401v4"})
            return httpx.Response(200, content=b"%PDF-1.7\nexample")
        self.fake_network(handler)
        self.assertTrue((await papers.download_pdf(PAPER.paper_id)).startswith(b"%PDF-"))
        self.assertEqual(calls, ["arxiv.org", "export.arxiv.org"])

    async def test_external_redirect_is_rejected_before_request(self):
        handler = Mock(return_value=httpx.Response(302, headers={"location": "http://127.0.0.1/private"}))
        self.fake_network(handler)
        with self.assertRaises(papers.PaperError):
            await papers.download_pdf(PAPER.paper_id)
        self.assertEqual(handler.call_count, 1)

    async def test_arbitrary_id_cannot_become_a_download_url(self):
        handler = Mock()
        self.fake_network(handler)
        for value in ("https://localhost/a", "../../file", "2005.11401?secret=x"):
            with self.assertRaises(papers.PaperError):
                await papers.download_pdf(value)
        handler.assert_not_called()

    async def test_non_pdf_and_oversized_downloads_are_rejected(self):
        body = b"<html>rate limited</html>"
        self.fake_network(lambda request: httpx.Response(200, content=body))
        with self.assertRaises(papers.PaperError):
            await papers.download_pdf(PAPER.paper_id)
        body = b"%PDF-" + b"0" * 100
        with patch.object(papers, "MAX_PDF_BYTES", 50):
            with self.assertRaises(papers.PaperError):
                await papers.download_pdf(PAPER.paper_id)


class PaperImportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory(prefix="techscout-papers-test-")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.ingest = Mock(return_value=7)
        self.download = AsyncMock(return_value=b"%PDF-1.7\nexample")
        self.search = AsyncMock(return_value=[PAPER])
        for patcher in (
            patch.object(knowledge, "RAW_ROOT", root / "raw"),
            patch.object(knowledge, "MANIFEST_PATH", root / "index/imports.json"),
            patch.object(knowledge, "ingest_document", self.ingest),
            patch("backend.router.papers.download_pdf", self.download),
            patch("backend.router.papers.search_papers", self.search),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_import_reuses_pipeline_records_provenance_and_deduplicates(self):
        response = await self.client.post("/api/knowledge/papers/import", json={"paper_id": "2005.11401"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["document"]["chunk_count"], 7)
        self.assertEqual(result["document"]["paper"]["page_url"], PAPER.page_url)
        self.assertEqual(result["document"]["name"], "arxiv-2005.11401v4.pdf")
        again = await self.client.post("/api/knowledge/papers/import", json={"paper_id": "2005.11401v4"})
        self.assertTrue(again.json()["duplicate"])
        self.download.assert_awaited_once()
        self.ingest.assert_called_once()
        listing = await self.client.get("/api/knowledge/documents")
        self.assertEqual(listing.json()["documents"][0], result["document"])

    async def test_import_failure_does_not_claim_success_and_can_retry(self):
        self.ingest.side_effect = RuntimeError("private error")
        response = await self.client.post("/api/knowledge/papers/import", json={"paper_id": PAPER.paper_id})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)
        self.ingest.side_effect = None
        self.ingest.return_value = 7
        response = await self.client.post("/api/knowledge/papers/import", json={"paper_id": PAPER.paper_id})
        self.assertEqual(response.json()["document"]["status"], "indexed")

    async def test_invalid_id_is_rejected_without_search(self):
        response = await self.client.post("/api/knowledge/papers/import", json={"paper_id": "../../file"})
        self.assertEqual(response.status_code, 400)
        self.search.assert_not_awaited()

    async def test_search_endpoint_returns_metadata_without_downloading(self):
        response = await self.client.get("/api/knowledge/papers/search", params={"query": "RAG"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["papers"][0]["paper_id"], PAPER.paper_id)
        self.download.assert_not_awaited()
        self.ingest.assert_not_called()
