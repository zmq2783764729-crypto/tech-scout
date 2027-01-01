import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

from agent.rag.retrieval.multi_query import Rewrites, expand, fuse
from agent.rag.retrieval.retriever import retrieve
from agent.telemetry import Trace


class FusionTests(unittest.TestCase):
    def test_single_route_keeps_order(self):
        self.assertEqual(fuse([]), [])
        self.assertEqual(fuse([[], []]), [])
        self.assertEqual(fuse([["b", "a", "b", "c"]]), ["b", "a", "c"])

    def test_protects_original_and_caps_candidates(self):
        original = [str(i) for i in range(20)]
        result = fuse([original, ["new", "12", "11"], ["new", "11"]])
        self.assertEqual(result[:10], original[:10])
        self.assertIn("new", result)
        self.assertEqual(len(result), 20)
        self.assertEqual(len(set(result)), 20)

    def test_duplicate_vote_does_not_inflate_rank(self):
        self.assertEqual(fuse([[], ["a", "b", "b"], ["c"]]), ["a", "c", "b"])


def hit(key, locator="p1"):
    return {"chunk_id": key, "entity": {"text": "text " + key, "source_id": "source",
            "source": "doc.pdf", "locator": locator}}


class MultiQueryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"RAG_MULTI_QUERY": "true"}))
        self.generate = self.enterContext(patch("agent.rag.retrieval.multi_query.LLMClient.generate"))
        self.generate.return_value = Rewrites(queries=["reformulation", "keywords"])
        self.rerank = self.enterContext(patch("agent.rag.retrieval.retriever.rerank"))
        self.store = Mock(search_filter="user_id == 31")
        self.store.client.search.return_value = [[hit("a")], [hit("b"), hit("z", "References")],
                                                [hit("b"), hit("c")]]
        self.embedder = Mock(embed=AsyncMock(return_value=[[1], [2], [3]]))

    async def test_no_duplicates_or_blank_rewrites(self):
        self.generate.return_value = Rewrites(queries=[" QUERY ", " "])
        self.assertEqual(await expand("query"), ["query"])
        self.generate.return_value = Rewrites(queries=[" a ", "A"])
        self.assertEqual(await expand("query"), ["query", "a"])
        self.generate.return_value = Rewrites(queries=["x" * 351])
        self.assertEqual(await expand("query"), ["query"])

    async def test_failed_rewrite_uses_original(self):
        for error in [TimeoutError(), ValueError("invalid output"), KeyError("missing key")]:
            self.generate.side_effect = error
            self.assertEqual(await expand("q"), ["q"])

    async def test_switch_off(self):
        self.store.client.search.return_value = [[hit("m")]]
        self.embedder.embed.return_value = [[1]]
        with patch.dict(os.environ, {"RAG_MULTI_QUERY": "false"}):
            await retrieve("original", self.embedder, self.store)
        self.generate.assert_not_awaited()
        self.embedder.embed.assert_awaited_once_with(["original"])

    async def test_batch_privacy_rerank_and_trace(self):
        with Trace("test").capture() as trace:
            await retrieve("original", self.embedder, self.store, top_k=2)
        self.assertFalse(self.generate.await_args.kwargs["include_preferences"])
        self.embedder.embed.assert_awaited_once_with(["original", "reformulation", "keywords"])
        self.store.client.search.assert_called_once()
        args = self.store.client.search.call_args.kwargs
        self.assertEqual((args["filter"], args["data"], args["limit"]), ("user_id == 31", [[1], [2], [3]], 20))
        self.rerank.assert_awaited_once()
        query, pool = self.rerank.await_args.args
        self.assertEqual((query, self.rerank.await_args.kwargs["top_n"]), ("original", 2))
        self.assertEqual([item.chunk_id for item in pool], ["a", "b", "c"])
        self.assertEqual(next(s["items"] for s in trace.steps if s["name"] == "milvus.search"), 3)
        self.assertNotIn("reformulation", str(trace.steps))
