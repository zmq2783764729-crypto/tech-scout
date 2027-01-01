"""检索策略边界和从工具注册到重排的集成测试，不访问真实模型或向量库。"""
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

from agent.rag.pipeline import RAGPipeline
from agent.rag.reranking.adaptive import choose_k, token_lengths
from agent.telemetry import Trace
from agent.tools.registry import build_tools


class AdaptiveSelectionTests(unittest.TestCase):
    def test_sharp_gap_near_head(self):
        self.assertEqual(choose_k([.98, .96, .31, .30], [100]*4), (2, "gap"))
        self.assertEqual(choose_k([.91, .53, .49], [100]*3), (2, "gap"))

    def test_close_candidates_extend_only_to_six(self):
        self.assertEqual(choose_k([.90, .87, .85, .78, .65], [100]*5), (4, "close"))
        self.assertEqual(choose_k([.86]*10, [100]*10), (6, "close"))

    def test_weak_ties_do_not_expand(self):
        self.assertEqual(choose_k([.22]*6, [100]*6), (3, "base"))

    def test_bad_scores_keep_ranked_prefix(self):
        for invalid in [None, True, "0.95", float("nan"), float("inf"), -.1, 1.1, .25]:
            self.assertEqual(choose_k([invalid, .83, .8, .8], [100]*4), (3, "no_score"))
        self.assertEqual(choose_k([], [100]*5), (3, "no_score"))

    def test_budget_preserves_prefix_and_handles_short_lists(self):
        self.assertEqual(choose_k([.9]*6, [450]*6), (4, "budget"))
        self.assertEqual(choose_k([.9]*2, [1801, 1]), (0, "budget"))
        self.assertEqual(choose_k([], []), (0, "base"))
        self.assertEqual(choose_k([.9], [1800]), (1, "base"))

    def test_tokenizer_unavailable(self):
        with patch("agent.rag.reranking.adaptive.tiktoken.get_encoding", side_effect=OSError):
            self.assertEqual(token_lengths(["RAG", "问"]), [3, 3])


class AdaptiveToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"RERANK_MODEL": "demo", "RERANK_API_KEY": "test",
                                               "RERANK_BASE_URL": "https://test", "RAG_ADAPTIVE_TOP_K": "true",
                                               "RAG_MULTI_QUERY": "false"}))
        sdk = self.enterContext(patch("agent.rag.reranking.reranker.AsyncOpenAI"))
        self.post = sdk.return_value.__aenter__.return_value.post
        self.enterContext(patch("agent.rag.reranking.reranker.token_lengths", side_effect=lambda texts: [90]*len(texts)))
        self.store = Mock(search_filter="user_id == 7")
        self.store.client.search.return_value = [[
            {"chunk_id": str(i), "entity": {"text": f"passage {i}", "source_id": "doc",
             "source": "file", "locator": str(i)}} for i in range(8)
        ]]
        embedder = Mock(embed=AsyncMock(return_value=[[.2, .3]]))
        self.tools = build_tools(rag=RAGPipeline(embedder, self.store, strategy="recursive"))

    async def run_query(self, args='{"query":"test"}'):
        with Trace("test").capture() as trace:
            result = await self.tools.execute("researcher", "retrieve_knowledge", args)
        self.assertNotIn("error", result)
        step = next(s for s in trace.steps if s["name"] == "rerank")
        return [r["chunk_id"] for r in result["evidence"]], step

    async def test_default_agent_call_uses_scores_and_private_filter(self):
        self.post.return_value = {"results": [{"index": i, "relevance_score": .8} for i in reversed(range(6))],
                                  "usage": {"total_tokens": 1450}}
        ids, step = await self.run_query()
        self.assertEqual(ids, ["5", "4", "3", "2", "1", "0"])
        self.assertEqual(self.store.client.search.call_args.kwargs["filter"], "user_id == 7")
        self.assertEqual(self.store.client.search.call_args.kwargs["limit"], 20)
        self.assertEqual(self.post.await_args.kwargs["body"]["top_n"], 6)
        self.post.assert_awaited_once()
        self.assertEqual((step["selected"], step["selection"], step["evidence_tokens"]), (6, "close", 540))
        self.assertEqual(step["tokens"], 1450)

    async def test_missing_scores_keep_rerank_order(self):
        self.post.return_value = {"results": [{"index": i} for i in reversed(range(6))]}
        ids, step = await self.run_query()
        self.assertEqual(ids, ["5", "4", "3"])
        self.assertEqual(step["selection"], "no_score")

    async def test_explicit_k_and_switch(self):
        self.post.return_value = {"results": [{"index": 1}, {"index": 0}]}
        ids, step = await self.run_query('{"query":"test","top_k":2}')
        self.assertEqual((ids, step["selection"]), (["1", "0"], "fixed"))
        with patch.dict(os.environ, {"RAG_ADAPTIVE_TOP_K": "false"}):
            self.post.return_value = {"results": [{"index": i} for i in range(3)]}
            ids, step = await self.run_query()
            self.assertEqual((ids, step["selection"]), (["0", "1", "2"], "fixed"))

    async def test_invalid_ranking_falls_back_to_vector_order(self):
        self.post.return_value = {"results": [{"index": 2}]*6}
        ids, step = await self.run_query()
        self.assertEqual(ids, ["0", "1", "2"])
        self.assertEqual(step["selection"], "fallback")
        self.assertIn("error", step)
