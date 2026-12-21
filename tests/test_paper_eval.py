from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from openai.types import CompletionUsage

from evals.paper_report import findings, percentile, retrieval_score, token_total
from evals.paper_run import metered, safe_url, snapshot


class PaperEvaluationTests(unittest.IsolatedAsyncioTestCase):
    def test_missing_case_has_no_recall_denominator_even_with_correction_evidence(self):
        self.assertIsNone(retrieval_score({"kind": "missing", "evidence": [{"source": "p", "quote": "gold"}]}, []))

    def test_evidence_coverage_and_first_relevant_rank_have_distinct_meanings(self):
        case = {"kind": "compare", "evidence": [{"source": "p", "quote": "first fact", "unit": "a"}, {"source": "p", "quote": "second fact", "unit": "b"}]}
        hits = [{"source": "wrong", "text": "first fact second fact"}, {"source": "p", "text": "first\n fact"}]
        score = retrieval_score(case, hits)
        self.assertEqual((score["coverage"], score["mrr"]), (.5, .5))
        self.assertEqual(score["missing_units"], ["b"])

    def test_source_list_and_limitations_are_not_answer_claims(self):
        row = {"report": {"markdown": "# R\n\n- answer [E-real]\n\n## 限制与待解决问题\n\n- missing [E-extra]\n\n## 资料来源\n\n- [E-other]"}}
        self.assertEqual(findings(row), [{"text": "answer", "ids": ["E-real"]}])

    def test_unknown_tokens_remain_unknown_and_percentile_is_defined(self):
        self.assertEqual(token_total([{"usage": {"total_tokens": 12}}, {"usage": None}]), "12 + 1 次未知")
        self.assertAlmostEqual(percentile([1, 2, 3, 4], .95), 3.85)

    def test_service_metadata_cannot_contain_query_tokens_or_passwords(self):
        self.assertEqual(safe_url("https://user:private@example.test/v1?key=secret#token"), "https://example.test/v1")

    def test_snapshot_writes_only_to_an_isolated_collection(self):
        with TemporaryDirectory() as temporary, patch.dict(os.environ, EMBEDDING_MODEL="test"):
            root = Path(temporary)
            (root / "data/raw").mkdir(parents=True)
            (root / "data/index").mkdir()
            (root / "data/raw/p.pdf").write_bytes(b"paper")
            (root / "data/index/knowledge_imports.json").write_text(json.dumps({"p.pdf": {"embedding_model": "test"}}), encoding="utf-8")
            row = {"chunk_id": "chunk-a", "vector": [1., 0.], "text": "gold", "source_id": "p", "source": "p.pdf", "locator": "PDF 1"}
            store = Mock(collection_name="daily")
            store.client.query.side_effect = [[row], [{"chunk_id": "chunk-a"}]]
            store.client.has_collection.return_value = False
            with patch("evals.paper_run.ROOT", root), patch("evals.paper_run.SOURCES", {"p.pdf": (sha256(b"paper").hexdigest(), 1)}):
                config, rows = snapshot(store, root)
            self.assertEqual(config["source_collection"], "daily")
            self.assertTrue(store.collection_name.startswith("tech_scout_paper_eval_"))
            self.assertNotEqual(store.collection_name, "daily")
            store.upsert.assert_called_once()
            self.assertEqual(rows, [row])

    async def test_metering_observes_chat_embedding_and_rerank_usage_without_changing_outputs(self):
        async def chat(*args, **kwargs):
            return SimpleNamespace(usage=CompletionUsage(prompt_tokens=2, completion_tokens=3, total_tokens=5))

        async def embedding(*args, **kwargs):
            return SimpleNamespace(usage=SimpleUsage())

        async def post(*args, **kwargs):
            return {"results": [], "usage": {"total_tokens": 8}}

        with patch("evals.paper_run.AsyncCompletions.create", chat), patch("evals.paper_run.AsyncEmbeddings.create", embedding), patch("evals.paper_run.AsyncOpenAI.post", post):
            from evals.paper_run import AsyncCompletions, AsyncEmbeddings, AsyncOpenAI
            with metered() as usage:
                a = await AsyncCompletions.create(model="llm")
                await AsyncEmbeddings.create(model="embedding")
                b = await AsyncOpenAI.post(None, "/reranks", body={"model": "rerank"})
            self.assertEqual([e["category"] for e in usage], ["llm", "embedding", "rerank"])
            self.assertEqual([e["usage"]["total_tokens"] for e in usage], [5, 4, 8])
            self.assertEqual(a.usage.total_tokens, 5)
            self.assertEqual(b["usage"]["total_tokens"], 8)


class SimpleUsage:
    def model_dump(self):
        return {"total_tokens": 4}
