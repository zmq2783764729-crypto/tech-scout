"""文档级 IR 指标与 RRF；相关性标注不参与排序。"""

from math import log2
import re

import numpy as np


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def fuse(dense, lexical, lexical_weight=1., constant=60):
    scores = {}
    for ranking, weight in [(dense, 1.), (lexical, lexical_weight)]:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0.) + weight / (constant + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def parent_ranking(ranking, parents):
    # 保留物理名次：不能拿第 4 块补足前三块中的重复段落。
    return [parents[key] for key in ranking]


def score(ranking, gold, references=None):
    """Recall 使用所有正相关文档作分母；空 gold 不强行记作 0 或 1。"""
    if not gold:
        return None
    ranking = list(ranking)
    relevant = {key for key, grade in gold.items() if grade > 0}
    result = {f"recall@{k}": len(set(ranking[:k]) & relevant) / len(relevant) for k in [1, 3, 5, 10, 20, 50]}
    result["mrr@10"] = next((1 / rank for rank, key in enumerate(ranking[:10], 1) if key in relevant), 0.)
    seen, dcg = set(), 0.
    for rank, key in enumerate(ranking[:10], 1):
        if key not in seen:
            dcg += (2 ** gold.get(key, 0) - 1) / log2(rank + 1)
        seen.add(key)
    ideal = sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(sorted(gold.values(), reverse=True)[:10], 1))
    result["ndcg@10"] = dcg / ideal if ideal else 0.
    if references:
        result["best_reference_recall@3"] = max(len(set(ranking[:3]) & set(ref)) / len(set(ref)) for ref in references if ref)
    return result


def paired_interval(deltas, samples=2000):
    values = np.asarray(deltas, dtype=float)
    if not len(values):
        return None
    rng = np.random.default_rng(20261217)
    means = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return {"delta": float(values.mean()), "low": float(np.quantile(means, .025)), "high": float(np.quantile(means, .975)), "n": len(values)}
