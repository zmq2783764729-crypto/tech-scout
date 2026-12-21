"""验证评分口径、融合顺序和抽样隔离，不调用外部模型。"""

from math import log2
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from evals.public_metrics import fuse, paired_interval, parent_ranking, score, tokenize
from evals.public_run import freeze_contract


class PublicMetricsTests(unittest.TestCase):
    def test_changed_configuration_cannot_overwrite_frozen_results_contract(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            freeze_contract(path, {"model": "first"})
            freeze_contract(path, {"model": "first"})
            with self.assertRaisesRegex(ValueError, "新版本目录"):
                freeze_contract(path, {"model": "second"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"model": "first"})
    def test_recall_counts_all_gold_and_differs_from_hit_rate(self):
        result = score(["noise", "a"], {"a": 1, "b": 1})
        self.assertEqual(result["recall@3"], .5)
        self.assertEqual(result["mrr@10"], .5)
        self.assertAlmostEqual(result["ndcg@10"], (1 / log2(3)) / (1 + 1 / log2(3)))

    def test_graded_ndcg_uses_ideal_order(self):
        result = score(["low", "high"], {"high": 2, "low": 1})
        self.assertAlmostEqual(result["ndcg@10"], (1 + 3 / log2(3)) / (3 + 1 / log2(3)))

    def test_unanswerable_is_excluded_and_duplicate_chunks_do_not_inflate_recall(self):
        self.assertIsNone(score(["noise"], {}))
        self.assertEqual(parent_ranking(["a1", "a2", "b1"], {"a1": "a", "a2": "a", "b1": "b"}), ["a", "a", "b"])
        self.assertEqual(score(["a", "a"], {"a": 1, "b": 1})["recall@3"], .5)

    def test_cutoff_does_not_pull_extra_chunks_after_parent_deduplication(self):
        result = score(["a", "a", "a", "b"], {"b": 1})
        self.assertEqual(result["recall@3"], 0)
        self.assertEqual(result["mrr@10"], .25)
        self.assertLessEqual(score(["a", "a"], {"a": 1})["ndcg@10"], 1)

    def test_rrf_rewards_agreement_and_keeps_ties_deterministic(self):
        self.assertEqual(fuse(["a", "shared"], ["b", "shared"])[0], "shared")
        self.assertEqual(fuse(["z"], ["a"]), ["a", "z"])
        self.assertEqual(fuse(["a"], ["b"], lexical_weight=2)[0], "b")

    def test_bootstrap_is_paired_reproducible_and_zero_when_equal(self):
        self.assertEqual(paired_interval([0, 0]), {"delta": 0., "low": 0., "high": 0., "n": 2})
        self.assertEqual(paired_interval([.5, -.2, .1]), paired_interval([.5, -.2, .1]))

    def test_lexical_tokenizer_handles_identifiers(self):
        self.assertEqual(tokenize("BM25, BERT-base; 10.2%"), ["bm25", "bert", "base", "10", "2"])


if __name__ == "__main__":
    unittest.main()
