import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

import httpx

from backend.router import knowledge
from backend.main import create_app


class KnowledgeImportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = TemporaryDirectory(prefix="techscout-knowledge-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.manifest = self.root / "index" / "imports.json"
        self.ingest = Mock(return_value=3)
        for patcher in (
            patch.object(knowledge, "RAW_ROOT", self.raw),
            patch.object(knowledge, "MANIFEST_PATH", self.manifest),
            patch.object(knowledge, "ingest_document", self.ingest),
            patch.dict(os.environ, {"MILVUS_COLLECTION": "test_docs"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def upload(self, filename="notes.md", content=b"Background jobs return a job ID."):
        return await self.client.post(
            "/api/knowledge/import", params={"filename": filename},
            content=content, headers={"Content-Type": "application/octet-stream"},
        )

    async def documents(self):
        response = await self.client.get("/api/knowledge/documents")
        self.assertEqual(response.status_code, 200)
        return response.json()["documents"]

    async def test_existing_file_is_untracked_until_imported(self):
        self.assertEqual(await self.documents(), [])
        (self.raw / "old.txt").write_text("Existing local material", encoding="utf-8")
        document = (await self.documents())[0]
        self.assertEqual(document["name"], "old.txt")
        self.assertEqual(document["status"], "untracked")
        self.assertIsNone(document["chunk_count"])
        self.ingest.assert_not_called()

    async def test_import_saves_file_and_lists_confirmed_success(self):
        content = "# 耗时任务\n返回任务编号".encode("utf-8")
        response = await self.upload("知识.md", content)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()["duplicate"])
        document = response.json()["document"]
        self.assertEqual(document["status"], "indexed")
        self.assertEqual(document["chunk_count"], 3)
        self.assertEqual(document["size_bytes"], len(content))
        self.assertTrue(document["imported_at"])
        self.assertEqual((self.raw / "知识.md").read_bytes(), content)
        self.ingest.assert_called_once_with(self.raw / "知识.md")
        self.assertEqual((await self.documents())[0], document)

    async def test_identical_upload_is_idempotent(self):
        first = await self.upload()
        second = await self.upload()
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["duplicate"])
        self.assertEqual(first.json()["document"], second.json()["document"])
        self.ingest.assert_called_once()

    async def test_same_name_with_different_content_does_not_overwrite(self):
        await self.upload(content=b"Original knowledge")
        response = await self.upload(content=b"Changed knowledge")
        self.assertEqual(response.status_code, 409)
        self.assertEqual((self.raw / "notes.md").read_bytes(), b"Original knowledge")
        self.ingest.assert_called_once()

    async def test_utf8_bom_and_uppercase_extension_are_supported(self):
        content = "\ufeff中文资料".encode("utf-8")
        response = await self.upload("Notes.MD", content)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((self.raw / "Notes.MD").read_bytes(), content)

    async def test_pdf_binary_is_preserved_and_duplicate_import_is_skipped(self):
        content = b"%PDF-1.7\n%\xff\xfe\x00\nPDF binary test\n%%EOF"
        response = await self.upload("paper.PDF", content)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["document"]["chunk_count"], 3)
        self.assertEqual((self.raw / "paper.PDF").read_bytes(), content)
        self.ingest.assert_called_once_with(self.raw / "paper.PDF")
        self.assertEqual((await self.documents())[0]["status"], "indexed")

        duplicate = await self.upload("paper.PDF", content)
        self.assertEqual(duplicate.status_code, 200, duplicate.text)
        self.assertTrue(duplicate.json()["duplicate"])
        self.ingest.assert_called_once()

    async def test_existing_pdf_is_listed_without_claiming_it_is_indexed(self):
        (self.raw / "paper.pdf").write_bytes(b"%PDF-1.7\nexisting PDF")
        document = (await self.documents())[0]
        self.assertEqual(document["name"], "paper.pdf")
        self.assertEqual(document["status"], "untracked")
        self.ingest.assert_not_called()

    async def test_non_pdf_content_is_rejected_before_ingestion(self):
        for content in (b"", b"not a PDF", b"x" * 1024 + b"%PDF-1.7"):
            with self.subTest(content_length=len(content)):
                response = await self.upload("paper.pdf", content)
                self.assertEqual(response.status_code, 400)
        self.ingest.assert_not_called()
        self.assertEqual(list(self.raw.iterdir()), [])

    async def test_pdf_has_a_separate_size_limit_from_text(self):
        limits = (await self.client.get("/api/knowledge/documents")).json()
        self.assertEqual(limits["max_file_bytes"], 2 * 1024 * 1024)
        self.assertEqual(limits["max_pdf_bytes"], 20 * 1024 * 1024)
        with patch.object(knowledge, "MAX_FILE_BYTES", 32), patch.object(knowledge, "MAX_PDF_BYTES", 1024):
            content = b"%PDF-1.7\n" + b"x" * 100
            pdf = await self.upload("paper.pdf", content)
            text = await self.upload("notes.txt", b"x" * 100)
        self.assertEqual(pdf.status_code, 200, pdf.text)
        self.assertEqual(text.status_code, 413)
        self.assertFalse((self.raw / "notes.txt").exists())
        self.ingest.assert_called_once()

    async def test_chunked_pdf_upload_respects_its_size_limit(self):
        async def chunks():
            yield b"%PDF-1.7\n" + b"x" * 100
            yield b"x" * 100

        with patch.object(knowledge, "MAX_PDF_BYTES", 128):
            response = await self.upload("paper.pdf", chunks())
        self.assertEqual(response.status_code, 413)
        self.assertEqual(list(self.raw.iterdir()), [])
        self.ingest.assert_not_called()

    async def test_invalid_content_is_rejected_before_ingestion(self):
        for content, status in ((b"", 400), (b" \r\n\t", 400), (b"\xef\xbb\xbf  ", 400), (b"\xff\xfe\x00", 415)):
            with self.subTest(content=content):
                response = await self.upload(content=content)
                self.assertEqual(response.status_code, status)
        self.ingest.assert_not_called()
        self.assertEqual(list(self.raw.iterdir()), [])

    async def test_unsupported_file_types_are_rejected(self):
        for filename in ("notes.png", "notes.docx", "notes.html", "notes"):
            with self.subTest(filename=filename):
                response = await self.upload(filename)
                self.assertEqual(response.status_code, 415)
        self.ingest.assert_not_called()

    async def test_unsafe_windows_filenames_are_rejected(self):
        for filename in (
            "../outside.md", "folder/notes.md", "folder\\notes.md",
            "C:\\notes.md", "notes.txt:stream", "CON.txt", "NUL.md",
            "COM1.txt", "LPT9.md", "bad?.txt", "bad*.md", "bad<name>.md",
            "notes.md.", "notes.md ", "bad\x00.txt",
        ):
            with self.subTest(filename=filename):
                response = await self.upload(filename)
                self.assertEqual(response.status_code, 400)
        self.assertEqual(list(self.raw.iterdir()), [])
        self.ingest.assert_not_called()

    async def test_chunked_upload_cannot_bypass_size_limit(self):
        limit = (await self.client.get("/api/knowledge/documents")).json()["max_file_bytes"]

        async def chunks():
            yield b"a" * limit
            yield b"b"

        response = await self.upload(content=chunks())
        self.assertEqual(response.status_code, 413)
        self.assertEqual(list(self.raw.iterdir()), [])
        self.ingest.assert_not_called()

    async def test_failed_import_records_failure_and_can_retry(self):
        self.ingest.side_effect = RuntimeError("private-connection-token-do-not-expose")
        response = await self.upload()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private-connection-token", response.text)
        document = (await self.documents())[0]
        self.assertEqual(document["status"], "failed")
        self.assertIsNone(document["chunk_count"])
        self.assertNotIn("private-connection-token", document["error"])
        self.assertTrue((self.raw / "notes.md").exists())
        self.ingest.side_effect = None
        response = await self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["document"]["status"], "indexed")
        self.assertFalse(response.json()["duplicate"])
        self.assertEqual(self.ingest.call_count, 2)

    async def test_corrupt_import_records_are_not_silently_replaced(self):
        self.manifest.parent.mkdir(parents=True)
        self.manifest.write_text("{ invalid json", encoding="utf-8")
        for response in (
            await self.client.get("/api/knowledge/documents"),
            await self.upload(),
        ):
            self.assertGreaterEqual(response.status_code, 500)
        self.assertEqual(self.manifest.read_text(encoding="utf-8"), "{ invalid json")
        self.ingest.assert_not_called()

    async def test_collection_change_requires_a_new_import(self):
        await self.upload()
        with patch.dict(os.environ, {"MILVUS_COLLECTION": "another_collection"}):
            self.assertEqual((await self.documents())[0]["status"], "untracked")
            response = await self.upload()
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["duplicate"])
        self.assertEqual(self.ingest.call_count, 2)

    async def test_external_file_edit_requires_a_different_name(self):
        await self.upload(content=b"Original knowledge")
        (self.raw / "notes.md").write_bytes(b"Externally changed knowledge")
        self.assertEqual((await self.documents())[0]["status"], "changed")
        response = await self.upload(content=b"Externally changed knowledge")
        self.assertEqual(response.status_code, 409)
        self.assertEqual((self.raw / "notes.md").read_bytes(), b"Externally changed knowledge")
        self.ingest.assert_called_once()

    async def test_parallel_identical_uploads_only_ingest_once(self):
        def ingest_slowly(path):
            time.sleep(0.03)
            return 3

        self.ingest.side_effect = ingest_slowly
        first, second = await asyncio.gather(self.upload(), self.upload())
        self.assertEqual([first.status_code, second.status_code], [200, 200])
        self.assertEqual(sorted([first.json()["duplicate"], second.json()["duplicate"]]), [False, True])
        self.ingest.assert_called_once()


if __name__ == "__main__":
    unittest.main()
