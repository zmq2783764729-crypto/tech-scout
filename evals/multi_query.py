"""固定原查询、候选预算、重排模型和标签，配对比较单查询和多查询。"""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from statistics import mean

from agent.rag.embedding.embedder import Embedder
from agent.rag.retrieval.multi_query import PROMPT, expand, fuse
from agent.rag.reranking.adaptive import MAX_K, choose_k, token_lengths
from agent.rag.reranking.reranker import rank_candidates
from agent.rag.storage.vector_store import VectorStore
from agent.schemas import Evidence
from agent.telemetry import Trace
from evals.adaptive_topk import DIRECTORY, load_scores, read_rows
from evals.public_metrics import paired_interval


async def collect(name, fetch, limit):
    folder = DIRECTORY / name
    cases = read_rows(folder / "cases.jsonl")
    docs = read_rows(folder / "documents.jsonl")
    candidates = read_rows(folder / "candidates.jsonl")
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    collection = index["collection"]
    if collection != f"tech_scout_public_{name}_{index['fingerprint'][:12]}":
        raise ValueError("只允许公开评测集合")
    baseline = (await load_scores(name, "test", False))[:limit]
    settings = [os.getenv(key) for key in ("LLM_MODEL", "RESEARCHER_MODEL", "EMBEDDING_MODEL",
                "RERANK_MODEL", "LLM_BASE_URL", "RESEARCHER_BASE_URL", "EMBEDDING_BASE_URL",
                "RERANK_BASE_URL", "LLM_REASONING_EFFORT", "RESEARCHER_REASONING_EFFORT")]
    digest = sha256(json.dumps([settings, collection, PROMPT, MAX_K, "rrf20-anchor10-v1"]).encode())
    for file in ("cases", "documents", "candidates"):
        digest.update((folder / f"{file}.jsonl").read_bytes())
    cache = DIRECTORY.parent / "multi-query"
    cache.mkdir(exist_ok=True)
    path = cache / f"{name}-{digest.hexdigest()[:16]}.jsonl"
    results = read_rows(path) if path.exists() else {}
    pending = [c["id"] for c, _, _ in baseline if c["id"] not in results]
    if pending:
        if not fetch:
            raise RuntimeError(f"{name} 缺 {len(pending)} 个结果，使用 --fetch 请求模型")
        client = VectorStore(evaluation=True).client
        if not client.has_collection(collection):
            raise ValueError("需要原有公开评测集合")
    semaphore = asyncio.Semaphore(5)

    async def run(key):
        async with semaphore:
            with Trace("multi_query").capture() as trace:
                case = cases[key]
                query = case["query"]
                queries = await expand(query)
                rankings = [candidates[key]["dense"][:20]]
                if len(queries) > 1:
                    vectors = await Embedder().embed(queries[1:])
                    scope = f"source_id == {json.dumps(case['paper'])}" if name == "qasper" else ""
                    hits = await asyncio.to_thread(client.search, collection_name=collection, data=vectors,
                                                   anns_field="vector", limit=20, filter=scope)
                    rankings.extend([[str(hit["chunk_id"]) for hit in group] for group in hits])
                pool = fuse(rankings)
                items = [Evidence(chunk_id=i, evidence_id=f"E-{i}", source_id=docs[i]["paper"],
                                  source=docs[i]["paper"], locator=docs[i]["locator"], text=docs[i]["text"])
                         for i in pool]
                usage = {"name": "rerank"}
                ranked, scores = await rank_candidates(query, items, min(MAX_K, len(pool)), usage)
                row = {"id": key, "queries": queries, "rankings": rankings, "pool": pool,
                       "order": [d.chunk_id for d in ranked], "scores": scores, "rerank": usage.get("tokens"),
                       "rewrite": sum(s.get("tokens", 0) for s in trace.steps if s["kind"] == "generation"),
                       "embedding": sum(s.get("tokens", 0) for s in trace.steps if s["kind"] == "embedding"),
                       "rewrite_ms": next(s["duration_ms"] for s in trace.steps if s["name"] == "rag.rewrite")}
                with path.open("a", encoding="utf-8") as stream:
                    print(json.dumps(row, allow_nan=False), file=stream)
                results[key] = row
                if len(results) % 20 == 0:
                    print(name, len(results), flush=True)

    if pending:
        try:
            await asyncio.gather(*(run(key) for key in pending))
        finally:
            client.close()
    return baseline, docs, [results[c["id"]] for c, _, _ in baseline]


def compare(baseline, docs, results):
    """先由排序分数选出证据，再用人工标注评分。"""
    records = {"single": [], "multi": []}
    for (case, original, scores), row in zip(baseline, results, strict=True):
        if case["id"] != row["id"] or fuse(row["rankings"]) != row["pool"]:
            raise ValueError("缓存题目或融合逻辑不匹配")
        gold = {i for i, grade in case["gold"].items() if grade > 0}

        def coverage(ids):
            return len({docs[i]["parent"] for i in ids} & gold) / len(gold)

        for name, pool, order, values in [
            ("single", row["rankings"][0], [d["id"] for d in original], scores),
            ("multi", row["pool"], row["order"], row["scores"]),
        ]:
            lengths = token_lengths([docs[i]["text"] for i in order])
            k, _ = choose_k(values, lengths)
            records[name].append({"candidate@20": coverage(pool), "rerank@3": coverage(order[:3]),
                                  "adaptive": coverage(order[:k]), "k": k, "tokens": sum(lengths[:k])})

    report = {name: {metric: mean(r[metric] for r in rows) for metric in rows[0]}
              for name, rows in records.items()}
    for metric in ("candidate@20", "rerank@3", "adaptive"):
        diff = [b[metric] - a[metric] for a, b in zip(records["single"], records["multi"])]
        report[metric] = {**paired_interval(diff), "better": sum(d > 0 for d in diff),
                          "worse": sum(d < 0 for d in diff)}
    report["usage"] = {key: sum(row[key] for row in results) for key in ("embedding", "rewrite", "rerank")}
    report["mean_rewrite_ms"] = mean(row["rewrite_ms"] for row in results)
    report["mean_new_chunks"] = mean(len(set(r["pool"]) - set(r["rankings"][0])) for r in results)
    report["query_count"] = dict(Counter(len(row["queries"]) for row in results))
    return report


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for name in ("qasper", "scifact"):
        data = await collect(name, args.fetch, args.limit)
        print(name, json.dumps(compare(*data), indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
