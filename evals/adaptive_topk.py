"""复用公开评测候选。默认只读本地缓存，--fetch 才会请求付费重排。"""
import argparse
import asyncio
from collections import Counter
from hashlib import sha256
import json
import os
from statistics import mean

from agent.rag.reranking.adaptive import MAX_K, choose_k, token_lengths
from agent.rag.reranking.reranker import rank_candidates
from agent.schemas import Evidence
from evals.public_data import DIRECTORY
from evals.public_metrics import paired_interval


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return {r["id"]: r for r in map(json.loads, stream)}


async def load_scores(name, split, fetch):
    folder = DIRECTORY / name
    docs = read_rows(folder / "documents.jsonl")
    cases = read_rows(folder / "cases.jsonl")
    candidates = read_rows(folder / "candidates.jsonl")
    cases = {k: c for k, c in cases.items() if c["split"] == split and c["gold"]}
    if not cases:
        raise ValueError("没有带标注的评测题")
    fingerprint = sha256()
    for filename in ("cases.jsonl", "documents.jsonl", "candidates.jsonl"):
        fingerprint.update((folder / filename).read_bytes())
    model = os.environ["RERANK_MODEL"]
    fingerprint.update(f"{model}/{os.getenv('RERANK_BASE_URL')}/{MAX_K}".encode())
    out = DIRECTORY.parent / "adaptive-topk"
    out.mkdir(exist_ok=True)
    path = out / f"{name}-{split}-{fingerprint.hexdigest()[:16]}.jsonl"
    scored = read_rows(path) if path.exists() else {}
    pending = [k for k in cases if k not in scored]
    if pending and not fetch:
        raise RuntimeError(f"{name} 缺少 {len(pending)} 题的分数。使用 --fetch 调用重排服务。")

    async def collect(key):
        items = [Evidence(chunk_id=k, evidence_id=f"E-{k}", source_id=docs[k]["paper"],
                          source=docs[k]["paper"], locator=docs[k]["locator"], text=docs[k]["text"])
                 for k in candidates[key]["dense"][:20]]
        usage = {"name": "rerank"}
        ranked, scores = await rank_candidates(cases[key]["query"], items, min(MAX_K, len(items)), usage)
        row = {"id": key, "model": model, "order": [e.chunk_id for e in ranked],
               "scores": scores, "tokens": usage.get("tokens")}
        with path.open("a", encoding="utf-8") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        scored[key] = row

    for start in range(0, len(pending), 3):
        await asyncio.gather(*(collect(k) for k in pending[start:start + 3]))
        if start % 30 == 0:
            print(name, split, len(scored), "/", len(cases), flush=True)
    print(path.name, len(scored), "rows", sum(r["tokens"] or 0 for r in scored.values()), "reported rerank tokens")
    return [(cases[k], [docs[i] for i in scored[k]["order"]], scored[k]["scores"]) for k in cases]


def compare(rows):
    """所有方案共用同一份排序，先确定 K，再读取人工标签计算覆盖率。"""
    stats = {name: [] for name in ("fixed3", "fixed4", "fixed5", "adaptive")}
    reasons = Counter()
    for case, docs, scores in rows:
        lengths = token_lengths(d["text"] for d in docs)
        chosen, reason = choose_k(scores, lengths)
        reasons[reason] += 1
        gold = {k for k, grade in case["gold"].items() if grade > 0}
        for name, values in stats.items():
            k = chosen if name == "adaptive" else min(int(name[-1]), len(docs))
            matched = {d["parent"] for d in docs[:k]} & gold
            values.append((len(matched) / len(gold), k, sum(lengths[:k])))
    report = {"n": len(rows), "reasons": dict(reasons)}
    for name, values in stats.items():
        recalls, counts, tokens = zip(*values)
        report[name] = {"coverage": mean(recalls), "hits": sum(r > 0 for r in recalls),
                        "k": mean(counts), "tokens": mean(tokens)}
    diff = [a[0] - b[0] for a, b in zip(stats["adaptive"], stats["fixed3"])]
    report["change"] = {**paired_interval(diff), "improved": sum(d > 0 for d in diff),
                        "regressed": sum(d < 0 for d in diff)}
    report["distribution"] = dict(sorted(Counter(v[1] for v in stats["adaptive"]).items()))
    return report


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    for name in (["scifact"] if args.train else ["qasper", "scifact"]):
        rows = await load_scores(name, "train" if args.train else "test", args.fetch)
        print(json.dumps(compare(rows), indent=2))


if __name__ == "__main__":
    asyncio.run(main())
