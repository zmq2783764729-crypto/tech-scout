"""真实模型公开评测；缓存、独立索引、配对排序与生产 Researcher 入口。"""

import argparse
import asyncio
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from rank_bm25 import BM25Okapi

from agent.llm import LLMClient
from agent.rag.answer import quick_report
from agent.rag.embedding.embedder import Embedder
from agent.rag.reranking.reranker import _rerank, rerank
from agent.telemetry import Trace
from agent.rag.storage.vector_store import VectorStore
from agent.runtime import tool_calls, warnings
from agent.schemas import Chunk, Evidence, ResearchRequest
from evals.measure import error_label
from evals.paper_run import append, code_hash, configuration, metered, save
from evals.public_data import DIRECTORY, ROOT
from evals.public_metrics import fuse, parent_ranking, score, tokenize


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def freeze_contract(path, contract):
    """模型、数据或执行逻辑改变时拒绝混用旧排序与回答。"""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != contract:
            raise ValueError("评测配置已改变；请设置 TECH_SCOUT_PUBLIC_EVAL_RUN 为新版本目录，不能混用旧缓存")
    else:
        save(path, contract)


def verify_cache_contract():
    sources = sorted([*ROOT.glob("agent/**/*.py"), *[ROOT / f"evals/{name}.py" for name in ["public_data", "public_metrics", "public_run"]]])
    contract = {"configuration": configuration(),
                "source_sha256": sha256(b"".join(str(p.relative_to(ROOT)).encode() + p.read_bytes() for p in sources)).hexdigest(),
                "inputs": {f"{name}/{file}": sha256((DIRECTORY / name / file).read_bytes()).hexdigest()
                           for name in ["scifact", "qasper"] for file in ["documents.jsonl", "cases.jsonl"]},
                "rrf_constant": 60, "lexical_weight_options": [.5, 1., 2.], "rerank_budgets": [20, 50]}
    freeze_contract(DIRECTORY / "cache_contract.json", contract)


class CachedEmbedder:
    """每批最多十条，四批并发；成功结果与实际 SDK 用量一同落盘。"""
    def __init__(self):
        self.directory = DIRECTORY / "embedding_cache"
        self.directory.mkdir(exist_ok=True)
        self.semaphore = asyncio.Semaphore(4)
        self.model = configuration()
        self.memory = {}

    async def batch(self, texts):
        if all(text in self.memory for text in texts):
            return [self.memory[text] for text in texts]
        key = digest([os.getenv("EMBEDDING_MODEL"), self.model["services"]["EMBEDDING_BASE_URL"], texts])
        path = self.directory / f"{key}.json"
        if path.exists():
            vectors = json.loads(path.read_text(encoding="utf-8"))["vectors"]
            self.memory.update(zip(texts, vectors))
            return vectors
        async with self.semaphore:
            # metered 在外层统一安装，避免并发的补丁相互覆盖。
            vectors = await Embedder().embed(texts)
            if len(vectors) != len(texts) or not np.isfinite(vectors).all():
                raise ValueError("Embedding 数量或数值无效")
            save(path, {"vectors": vectors, "model": os.getenv("EMBEDDING_MODEL")})
            self.memory.update(zip(texts, vectors))
            return vectors

    async def embed(self, texts):
        results = await asyncio.gather(*(self.batch(texts[start:start + 10]) for start in range(0, len(texts), 10)))
        return [vector for batch in results for vector in batch]


class PublicIndex:
    def __init__(self, name, embedder):
        self.name, self.directory, self.embedder = name, DIRECTORY / name, embedder
        self.docs = load_rows(self.directory / "documents.jsonl")
        self.cases = load_rows(self.directory / "cases.jsonl")
        self.by_id = {doc["id"]: doc for doc in self.docs}
        self.parents = {doc["id"]: doc["parent"] for doc in self.docs}
        self.indices, self.lexical = {}, {}
        self.store = None

    async def build(self):
        vectors = await self.embedder.embed([doc["text"] for doc in self.docs])
        raw = np.asarray(vectors, dtype=np.float32)
        self.vectors = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        fingerprint = digest([self.docs, os.getenv("EMBEDDING_MODEL"), sha256(raw.tobytes()).hexdigest()])
        self.store = VectorStore(evaluation=True)
        daily = self.store.collection_name
        self.store.collection_name = f"tech_scout_public_{self.name}_{fingerprint[:12]}"
        if not self.store.collection_name.startswith("tech_scout_public_") or self.store.collection_name == daily:
            raise ValueError("禁止写入日常集合")
        exists = self.store.client.has_collection(self.store.collection_name)
        count = self.store.client.query(self.store.collection_name, filter="", output_fields=["count(*)"],
                                       consistency_level="Strong")[0]["count(*)"] if exists else 0
        if count != len(self.docs):
            for start in range(0, len(self.docs), 200):
                # upsert 使中断恢复幂等；只会写入以上指纹命名的评测集合。
                part = self.docs[start:start + 200]
                self.store.upsert([Chunk(chunk_id=d["id"], text=d["text"], source_id=d["paper"],
                                         source=d["paper"], locator=d["locator"]) for d in part], vectors[start:start + 200])
            self.store.client.flush(collection_name=self.store.collection_name)
        # stats.row_count 可能包含 upsert 待回收的旧版本；强一致逻辑计数才是评分语料数。
        actual = self.store.client.query(self.store.collection_name, filter="", output_fields=["count(*)"], consistency_level="Strong")
        if actual[0]["count(*)"] != len(self.docs):
            raise ValueError("索引行数不匹配")
        for i, doc in enumerate(self.docs):
            self.indices.setdefault(doc["paper"] if self.name == "qasper" else "*", []).append(i)
        for scope, indices in self.indices.items():
            self.lexical[scope] = BM25Okapi([tokenize(self.docs[i]["text"]) for i in indices])
        save(self.directory / "index.json", {"fingerprint": fingerprint, "collection": self.store.collection_name,
             "daily_collection_unchanged": daily, "documents": len(self.docs), "dimension": raw.shape[1]})
        print(f"{self.name}: index ready, {len(self.docs)} rows", flush=True)

    def evidence(self, key):
        doc = self.by_id[key]
        return Evidence(chunk_id=key, evidence_id=f"E-{key}", text=doc["text"], source_id=doc["paper"],
                        source=doc["paper"], locator=doc["locator"])

    async def retrieve_candidates(self, query, paper=None):
        started = time.perf_counter()
        vector = await self.embedder.embed([query])
        embed_seconds = time.perf_counter() - started
        scope = paper if self.name == "qasper" else "*"
        indices = self.indices[scope]
        count = min(100, len(indices))
        begun = time.perf_counter()
        kwargs = {"filter": f"source_id == {json.dumps(paper)}"} if paper else {}
        hits = self.store.client.search(collection_name=self.store.collection_name, data=vector,
                                        anns_field="vector", limit=count, **kwargs)[0]
        dense = [str(hit["chunk_id"]) for hit in hits]
        dense_seconds = time.perf_counter() - begun
        query_vector = np.asarray(vector[0], dtype=np.float32)
        query_vector /= np.linalg.norm(query_vector)
        exact_scores = self.vectors[indices] @ query_vector
        exact_order = np.argsort(-exact_scores, kind="stable")[:count]
        exact = [self.docs[indices[int(i)]]["id"] for i in exact_order]
        begun = time.perf_counter()
        lexical_scores = self.lexical[scope].get_scores(tokenize(query))
        lexical_order = np.argsort(-lexical_scores, kind="stable")[:count]
        lexical = [self.docs[indices[int(i)]]["id"] for i in lexical_order]
        return {"dense": dense, "bm25": lexical, "exact": exact,
                "ann_overlap@100": len(set(dense) & set(exact)) / count,
                "timing": {"embedding": embed_seconds, "milvus": dense_seconds,
                           "bm25": time.perf_counter() - begun}}


async def prepare_candidates(index):
    path = index.directory / "candidates.jsonl"
    existing = {row["id"]: row for row in load_rows(path)}
    # 先批量缓存原始查询的向量，减少不必要的单条请求。
    await index.embedder.embed([c["query"] for c in index.cases])
    semaphore = asyncio.Semaphore(4)

    async def run(case):
        if case["id"] in existing:
            return
        async with semaphore:
            result = await index.retrieve_candidates(case["query"], case.get("paper"))
            row = {"id": case["id"], **result}
            append(path, row)
            existing[case["id"]] = row
    await asyncio.gather(*(run(c) for c in index.cases))
    return existing


def select_weight(index, candidates):
    trials = []
    for weight in [.5, 1., 2.]:
        scores = [score(fuse(candidates[c["id"]]["dense"], candidates[c["id"]]["bm25"], weight), c["gold"])
                  for c in index.cases if c["split"] == "train"]
        trials.append({"weight": weight, "recall@20": float(np.mean([s["recall@20"] for s in scores])),
                       "ndcg@10": float(np.mean([s["ndcg@10"] for s in scores]))})
    selected = max(trials, key=lambda r: (r["recall@20"], r["ndcg@10"], -r["weight"]))
    save(DIRECTORY / "train_selection.json", {"split": "SciFact train40 only", "trials": trials, "selected": selected})
    return selected["weight"]


async def ranked(index, query, candidates):
    started = time.perf_counter()
    try:
        evidence = await _rerank(query, [index.evidence(key) for key in candidates], len(candidates))
        return [e.chunk_id for e in evidence], {"success": True, "seconds": time.perf_counter() - started}
    except Exception as exc:
        return candidates, {"success": False, "seconds": time.perf_counter() - started, "error": error_label(exc)}


async def retrieval_experiment(index, candidates, weight):
    path = index.directory / "retrieval.jsonl"
    existing = {row["id"]: row for row in load_rows(path)}
    semaphore = asyncio.Semaphore(3)

    async def run(case):
        if case["split"] != "test" or case["id"] in existing:
            return
        async with semaphore:
            base = candidates[case["id"]]
            hybrid = fuse(base["dense"], base["bm25"], weight)
            rankings = {"bm25": base["bm25"], "dense": base["dense"], "exact": base["exact"], "hybrid": hybrid}
            calls = {}
            for name, pool in [("dense20_rerank", base["dense"][:20]), ("hybrid20_rerank", hybrid[:20]), ("hybrid50_rerank", hybrid[:50])]:
                if not case["gold"]:  # 无答案问题没有检索召回分母，只在真实 Agent 阶段测试拒答。
                    continue
                rankings[name], calls[name] = await ranked(index, case["query"], pool)
            scores = {name: score(parent_ranking(r, index.parents), case["gold"], case["references"]) for name, r in rankings.items()}
            append(path, {"id": case["id"], "kind": case["kind"], "rankings": rankings, "scores": scores, "rerank_calls": calls})
            if len(load_rows(path)) % 25 == 0:
                print(f"{index.name}: retrieval {len(load_rows(path))}", flush=True)
    await asyncio.gather(*(run(c) for c in index.cases))


class ScopedRAG:
    """评测适配器：沿用生产 Dense20+rerank，只固定论文范围并记录实际工具检索。"""
    def __init__(self, index, paper):
        self.index, self.paper = index, paper
        self.queries, self.hits = [], {}

    async def retrieve(self, query, top_k=None):
        started = time.perf_counter()
        candidates = await self.index.retrieve_candidates(query, self.paper)
        pool = [self.index.evidence(key) for key in candidates["dense"][:20]]
        with Trace("eval").capture() as trace:
            items = await rerank(query, pool, top_k)
        step = next((s for s in trace.steps if s["name"] == "rerank"), {})
        call = {"success": "error" not in step, "selection": step.get("selection"),
                "seconds": step.get("duration_ms", 0) / 1000}
        self.hits.update({item.chunk_id: item for item in items})
        self.queries.append({"query": query, "top_k": top_k, "ids": [item.chunk_id for item in items],
                             "rerank": call, "seconds": time.perf_counter() - started})
        return items


async def generation_experiment(index):
    path = index.directory / "generation.jsonl"
    existing = {row["id"] for row in load_rows(path)}
    semaphore = asyncio.Semaphore(3)

    async def run(case):
        if case["id"] in existing:
            return
        async with semaphore:
            started = time.perf_counter()
            rag = ScopedRAG(index, case["paper"])
            row = {"id": case["id"], "kind": case["kind"], "audit": case.get("audit", False)}
            calls_token, warnings_token = tool_calls.set([]), warnings.set([])
            try:
                request = ResearchRequest(question=case["query"], mode="rag", use_web=False)
                report = await quick_report(request, LLMClient(), rag)
                row.update(success=True, report=report.model_dump())
            except Exception as exc:
                row.update(success=False, error=error_label(exc))
            finally:
                row.update(seconds=time.perf_counter() - started, queries=rag.queries,
                           retrieved=[e.model_dump() for e in rag.hits.values()], warnings=warnings.get(), tools=tool_calls.get())
                row["union_score"] = score(parent_ranking(list(rag.hits), index.parents), case["gold"], case["references"])
                tool_calls.reset(calls_token)
                warnings.reset(warnings_token)
            append(path, row)
            if len(load_rows(path)) % 10 == 0:
                print(f"qasper: generation {len(load_rows(path))}", flush=True)
    await asyncio.gather(*(run(c) for c in index.cases))


async def main(args):
    verify_cache_contract()
    embedder = CachedEmbedder()
    indexes = [PublicIndex(name, embedder) for name in args.datasets]
    started = time.perf_counter()
    run_id = str(time.time_ns())
    config = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stage": args.stage,
              "code_sha256": code_hash(), **configuration(),
              "versions": {key: version(key) for key in ["openai", "pymilvus", "rank-bm25", "numpy", "tiktoken"]}}
    save(DIRECTORY / f"run-{run_id}.json", config)
    frozen = DIRECTORY / "frozen_code" / run_id
    for path in [*ROOT.glob("agent/**/*.py"), *ROOT.glob("evals/*.py"), ROOT / "docs/public_rag_evaluation_plan.md"]:
        target = frozen / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    try:
        with metered() as events:
            try:
                for index in indexes:
                    await index.build()
                    if args.stage == "embed":
                        continue
                    candidates = await prepare_candidates(index)
                    if index.name == "scifact":
                        weight = select_weight(index, candidates)
                    else:
                        weight = json.loads((DIRECTORY / "train_selection.json").read_text(encoding="utf-8"))["selected"]["weight"]
                    if args.stage in {"retrieval", "all"}:
                        await retrieval_experiment(index, candidates, weight)
                    if index.name == "qasper" and args.stage in {"generation", "all"}:
                        await generation_experiment(index)
            finally:
                for event in events:
                    append(DIRECTORY / "api_events.jsonl", {"run_id": run_id, **event})
    finally:
        for index in indexes:
            if index.store is not None:
                index.store.client.close()
        config["seconds"] = time.perf_counter() - started
        save(DIRECTORY / f"run-{run_id}.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["embed", "retrieval", "generation", "all"], default="all")
    parser.add_argument("--datasets", nargs="+", choices=["scifact", "qasper"], default=["scifact", "qasper"])
    asyncio.run(main(parser.parse_args()))
