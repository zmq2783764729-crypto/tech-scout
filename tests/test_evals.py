import asyncio
from collections import Counter
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from agent.rag.loading import loader
from agent.schemas import Evidence
from evals.dataset import collection_name, index_corpus, load_dataset
from evals.measure import AsyncCompletions, count_usage, measure, run_route
from evals.report import score, summarize


class EvalTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_root = loader.RAW_ROOT
        cls.cases, cls.chunks = load_dataset()

    def test_dataset_is_independent_and_labels_match_real_chunks(self):
        self.assertEqual(loader.RAW_ROOT, self.original_root)
        self.assertEqual(Counter(c.split for c in self.cases), {"dev": 8, "test": 16})
        self.assertEqual(Counter(c.kind for c in self.cases),
                         {"fact": 8, "compare": 8, "missing": 4, "condition": 4})
        for case in self.cases:
            for ref in case.evidence:
                self.assertTrue(ref.found_in(self.chunks), case.id)

    @patch.dict(os.environ, EMBEDDING_MODEL="small", EMBEDDING_BASE_URL="http://test")
    async def test_never_writes_to_application_collection(self):
        name = collection_name(self.chunks)
        store, embedder = Mock(), AsyncMock()
        with patch.dict(os.environ, MILVUS_COLLECTION=name):
            with self.assertRaises(ValueError):
                await index_corpus(store, embedder, self.chunks)
        store.client.has_collection.assert_not_called()
        store.upsert.assert_not_called()
        embedder.embed.assert_not_awaited()

    @patch.dict(os.environ, EMBEDDING_MODEL="small", EMBEDDING_BASE_URL="http://test")
    async def test_reuses_index_and_rejects_mixed_corpus(self):
        store, embedder = Mock(), AsyncMock()
        store.client.query.return_value = [{"chunk_id": c.chunk_id} for c in self.chunks]
        await index_corpus(store, embedder, self.chunks)
        store.client.query.return_value.append({"chunk_id": "unexpected"})
        with self.assertRaises(ValueError):
            await index_corpus(store, embedder, self.chunks)
        store.upsert.assert_not_called()
        embedder.embed.assert_not_awaited()

    def test_retrieval_and_inline_citation_are_separate(self):
        case = self.cases[0]
        chunk = next(c for c in self.chunks if case.evidence[0].found_in([c]))
        hit = Evidence(**chunk.model_dump(), evidence_id="E-real")
        wrong = hit.model_copy(update={"source": "other.md", "evidence_id": "E-wrong"})
        row = {"case": case.model_dump(), "route": "agents",
               "evidence": {"E-real": hit.model_dump(), "E-wrong": wrong.model_dump()},
               "body": "[E-wrong] [E-missing]\n## 审核备注\n[E-real]"}
        result = score(row)
        self.assertEqual((result["found"], result["cited"]), (1, 0))
        self.assertEqual(result["invalid"], ["E-missing"])
        row["body"] = "[证据ID：E-real][E-real]"
        self.assertEqual(score(row)["cited"], 1)
        self.assertEqual(score(row)["ids"], 1)

    async def test_source_list_does_not_count_as_citation(self):
        with patch("evals.measure.answer", AsyncMock(return_value="没有引用\n\n本次检索资料：\n[E-other]")):
            text, _ = await run_route("测试问题", "rag", Mock())
        self.assertEqual(text, "没有引用")

    async def test_concurrent_token_usage_preserves_unknown_and_restores_client(self):
        async def complete(number):
            await asyncio.sleep(0)
            return SimpleNamespace(usage=SimpleNamespace(total_tokens=number))

        with patch.object(AsyncCompletions, "create", complete):
            with count_usage() as usage:
                await asyncio.gather(*(AsyncCompletions.create(n) for n in [10, None, 30]))
            self.assertIs(AsyncCompletions.create, complete)
        self.assertEqual(usage["llm"], [10, None, 30])

    async def test_failure_record_is_visible_but_does_not_leak_response(self):
        with patch("evals.measure.run_route", side_effect=ValueError("private upstream message")):
            row = await measure(self.cases[0], "agents", Mock(), Mock())
        self.assertEqual(row["error"], "ValueError")
        self.assertEqual(summarize([row])[0], "0/1")
