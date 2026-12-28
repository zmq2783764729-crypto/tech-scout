import asyncio
import os
import time
import unittest
from unittest.mock import Mock, patch

from agent.rag import pipeline
from backend.router import knowledge
from private_api import PrivateApiCase


class KnowledgeImportTests(PrivateApiCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.folder = self.raw / "1"
        self.ingest = self.enterContext(patch.object(knowledge, "ingest_document", return_value=3))

    async def upload(self, filename="notes.md", content=b"Background jobs return a job ID."):
        return await self.client.post(
            "/api/knowledge/me/import", params={"filename": filename},
            content=content, headers={"Content-Type": "application/octet-stream"},
        )

    async def documents(self):
        response = await self.client.get("/api/knowledge/me/documents")
        self.assertEqual(response.status_code, 200)
        return response.json()["documents"]

    async def test_shared_files_remain_unlisted_and_untouched(self):
        path = self.raw / "old.txt"
        path.write_text("Existing local material", encoding="utf-8")
        self.assertEqual(await self.documents(), [])
        await self.upload("old.txt", b"new file")
        self.assertEqual(path.read_bytes(), b"Existing local material")
        self.assertEqual((self.folder / "old.txt").read_bytes(), b"new file")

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
        self.assertEqual((self.folder / "知识.md").read_bytes(), content)
        self.ingest.assert_called_once_with(
            self.folder / "知识.md", user_id=1, document_id=document["id"], strategy=None, ocr=False
        )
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
        self.assertEqual((self.folder / "notes.md").read_bytes(), b"Original knowledge")
        self.ingest.assert_called_once()

    async def test_utf8_bom_and_uppercase_extension_are_supported(self):
        content = "\ufeff中文资料".encode("utf-8")
        response = await self.upload("Notes.MD", content)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual((self.folder / "Notes.MD").read_bytes(), content)

    async def test_pdf_binary_is_preserved_and_duplicate_import_is_skipped(self):
        content = b"%PDF-1.7\n%\xff\xfe\x00\nPDF binary test\n%%EOF"
        response = await self.upload("paper.PDF", content)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["document"]["chunk_count"], 3)
        self.assertEqual((self.folder / "paper.PDF").read_bytes(), content)
        self.ingest.assert_called_once_with(
            self.folder / "paper.PDF", user_id=1, document_id=response.json()["document"]["id"],
            strategy=None, ocr=False,
        )
        self.assertEqual((await self.documents())[0]["status"], "indexed")

        duplicate = await self.upload("paper.PDF", content)
        self.assertEqual(duplicate.status_code, 200, duplicate.text)
        self.assertTrue(duplicate.json()["duplicate"])
        self.ingest.assert_called_once()

    async def test_same_filename_different_users_and_spoofed_query(self):
        a = await self.upload("notes.md", b"alice")
        other = await self.connect(2)
        url = "/api/knowledge/me/documents?user_id=1"
        self.assertEqual((await other.get(url)).json()["documents"], [])
        b = await other.post("/api/knowledge/me/import?filename=notes.md&user_id=1", content=b"bob")
        self.assertEqual(b.status_code, 200)
        self.assertNotEqual(a.json()["document"]["id"], b.json()["document"]["id"])
        self.assertEqual(self.ingest.call_args.kwargs["user_id"], 2)
        self.assertEqual((self.raw / "2" / "notes.md").read_bytes(), b"bob")
        self.assertEqual((self.folder / "notes.md").read_bytes(), b"alice")
        self.assertEqual([d["id"] for d in await self.documents()], [a.json()["document"]["id"]])

    async def test_non_pdf_content_is_rejected_before_ingestion(self):
        for content in (b"", b"not a PDF", b"x" * 1024 + b"%PDF-1.7"):
            with self.subTest(content_length=len(content)):
                response = await self.upload("paper.pdf", content)
                self.assertEqual(response.status_code, 400)
        self.ingest.assert_not_called()
        self.assertEqual(list(self.raw.iterdir()), [])

    async def test_pdf_has_a_separate_size_limit_from_text(self):
        limits = (await self.client.get("/api/knowledge/me/documents")).json()
        self.assertEqual(limits["max_file_bytes"], 2 * 1024 * 1024)
        self.assertEqual(limits["max_pdf_bytes"], 20 * 1024 * 1024)
        with patch.object(knowledge, "MAX_FILE_BYTES", 32), patch.object(knowledge, "MAX_PDF_BYTES", 1024):
            content = b"%PDF-1.7\n" + b"x" * 100
            pdf = await self.upload("paper.pdf", content)
            text = await self.upload("notes.txt", b"x" * 100)
        self.assertEqual(pdf.status_code, 200, pdf.text)
        self.assertEqual(text.status_code, 413)
        self.assertFalse((self.folder / "notes.txt").exists())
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
        limit = (await self.client.get("/api/knowledge/me/documents")).json()["max_file_bytes"]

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
        self.assertTrue((self.folder / "notes.md").exists())
        self.ingest.side_effect = None
        response = await self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["document"]["status"], "indexed")
        self.assertFalse(response.json()["duplicate"])
        self.assertEqual(self.ingest.call_count, 2)

    async def test_upload_forwards_chunk_strategy_and_ocr(self):
        response = await self.client.post(
            "/api/knowledge/me/import?filename=paper.pdf&strategy=recursive&ocr=true",
            content=b"%PDF-1.7\nexample",
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.ingest.call_args.kwargs["ocr"])
        self.assertEqual(self.ingest.call_args.kwargs["strategy"], "recursive")

    async def test_cli_login_and_upload_using_private_endpoint(self):
        path = self.root / "example.md"
        path.write_bytes(b"example")
        argv = ["pipeline", str(path), "--strategy", "markdown"]
        with patch("sys.argv", argv), patch("builtins.input", return_value="tester"), \
                patch.object(pipeline, "getpass", return_value="dummy-pass"), \
                patch.object(pipeline.httpx, "Client") as client, \
                patch.object(pipeline, "VectorStore") as store:
            post = client.return_value.__enter__.return_value.post
            post.return_value.json.side_effect = [
                {"access_token": "dummy-token"}, {"duplicate": False, "document": {"chunk_count": 1}}
            ]
            pipeline.main()
        store.assert_not_called()
        self.assertEqual([call.args[0] for call in post.call_args_list], [
            "/api/auth/login", "/api/knowledge/me/import",
        ])
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer dummy-token")
        self.assertEqual(post.call_args.kwargs["params"]["strategy"], "markdown")

    async def test_embedding_change_cannot_reuse_old_index(self):
        await self.upload()
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "another_model"}):
            response = await self.upload()
            self.assertEqual(response.status_code, 409)
        self.ingest.assert_called_once()

    async def test_external_file_edit_requires_a_different_name(self):
        await self.upload(content=b"Original knowledge")
        (self.folder / "notes.md").write_bytes(b"Externally changed knowledge")
        self.assertEqual((await self.upload(content=b"Original knowledge")).status_code, 409)
        response = await self.upload(content=b"Externally changed knowledge")
        self.assertEqual(response.status_code, 409)
        self.assertEqual((self.folder / "notes.md").read_bytes(), b"Externally changed knowledge")
        self.ingest.assert_called_once()

    async def test_parallel_identical_uploads_only_ingest_once(self):
        def ingest_slowly(path, **kwargs):
            time.sleep(0.03)
            return 3

        self.ingest.side_effect = ingest_slowly
        first, second = await asyncio.gather(self.upload(), self.upload())
        self.assertEqual([first.status_code, second.status_code], [200, 200])
        self.assertEqual(sorted([first.json()["duplicate"], second.json()["duplicate"]]), [False, True])
        self.ingest.assert_called_once()


if __name__ == "__main__":
    unittest.main()
