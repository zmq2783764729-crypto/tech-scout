"""论文评测：复制现有索引快照，配对检索，再运行真实自主 RAG。"""

import argparse
import asyncio
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch
from urllib.parse import urlsplit, urlunsplit

from openai import AsyncOpenAI
from openai.resources.chat.completions import AsyncCompletions
from openai.resources.embeddings import AsyncEmbeddings

from agent.llm import LLMClient
from agent.rag.answer import quick_report
from agent.rag.embedding.embedder import Embedder
from agent.rag.pipeline import RAGPipeline
from agent.rag.reranking.reranker import rerank
from agent.rag.storage.vector_store import VectorStore
from agent.runtime import tool_calls, warnings
from agent.schemas import Chunk, Evidence, ResearchRequest
from evals.measure import error_label

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "arxiv-2005.11401v4.pdf": ("23e3249e9a1e75418d82efecab0ea8c4d033b89c93742f63208d47ce01f21233", 43),
    "2012.09265.pdf": ("44b1cee70529aa9a54ec3da7a9b44661ace2bcf29978aa17c4973d289c9d4b84", 135),
}
FIELDS = ["chunk_id", "vector", "text", "source_id", "source", "locator"]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def append(path, data):
    with path.open("a", encoding="utf-8") as target:
        print(json.dumps(data, ensure_ascii=False), file=target, flush=True)


def safe_url(value):
    url = urlsplit(value or "")
    return urlunsplit((url.scheme, url.hostname or "", url.path, "", ""))


def code_hash():
    paths = sorted([*ROOT.glob("agent/**/*.py"), *ROOT.glob("evals/*.py")])
    return sha256(b"".join(str(p.relative_to(ROOT)).encode() + p.read_bytes() for p in paths)).hexdigest()


def configuration():
    return {"models": {key: os.getenv(key) for key in ("LLM_MODEL", "RESEARCHER_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL")},
            "services": {key: safe_url(os.getenv(key)) for key in ("LLM_BASE_URL", "RESEARCHER_BASE_URL", "EMBEDDING_BASE_URL", "RERANK_BASE_URL")},
            "reasoning_effort": os.getenv("RESEARCHER_REASONING_EFFORT", os.getenv("LLM_REASONING_EFFORT", ""))}


def load_cases():
    cases = [json.loads(line) for line in (ROOT / "evals/paper_cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(cases) != 24 or len({c["id"] for c in cases}) != 24:
        raise ValueError("论文题库必须有 24 个不同题号")
    if Counter(c["split"] for c in cases) != {"dev": 8, "test": 16}:
        raise ValueError("论文题库分组与冻结方案不符")
    return cases


def snapshot(store, directory):
    """只从日常集合读取；写入对象只能是指纹命名的独立评测集合。"""
    source_collection = store.collection_name
    manifest = json.loads((ROOT / "data/index/knowledge_imports.json").read_text(encoding="utf-8"))
    for name, (digest, _) in SOURCES.items():
        if sha256((ROOT / "data/raw" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"论文版本已变化：{name}")
        if manifest[name]["embedding_model"] != os.environ["EMBEDDING_MODEL"]:
            raise ValueError("索引登记的向量模型与当前配置不同")
    rows = store.client.query(collection_name=source_collection, filter=f"source in {json.dumps(list(SOURCES))}",
                              output_fields=FIELDS, limit=1000, consistency_level="Strong")
    rows.sort(key=lambda row: row["chunk_id"])
    if Counter(row["source"] for row in rows) != {name: count for name, (_, count) in SOURCES.items()}:
        raise ValueError("实际索引块数量与论文快照不符")
    if len({r["chunk_id"] for r in rows}) != len(rows) or len({len(r["vector"]) for r in rows}) != 1:
        raise ValueError("索引 ID 重复或向量维度不一致")
    content = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = sha256(content.encode()).hexdigest()
    name = f"tech_scout_paper_eval_{digest[:16]}"
    if name == source_collection:
        raise ValueError("禁止写入日常知识库")
    store.collection_name = name
    if store.client.has_collection(name):
        copied = store.client.query(collection_name=name, filter="", output_fields=FIELDS, limit=1000, consistency_level="Strong")
        copied.sort(key=lambda row: row["chunk_id"])
        if json.dumps(copied, sort_keys=True, ensure_ascii=False, separators=(",", ":")) != content:
            raise ValueError("已有评测集合与快照不一致")
    else:
        store.upsert([Chunk(**{k: v for k, v in row.items() if k != "vector"}) for row in rows],
                     [row["vector"] for row in rows])
        actual = store.client.query(collection_name=name, filter="", output_fields=["chunk_id"], limit=1000, consistency_level="Strong")
        if {r["chunk_id"] for r in actual} != {r["chunk_id"] for r in rows}:
            raise ValueError("快照写入未完整完成")
    (directory / "snapshot.json").write_text(content, encoding="utf-8")
    return {"source_collection": source_collection, "collection": name, "snapshot_sha256": digest,
            "chunks": dict(Counter(row["source"] for row in rows)), "dimension": len(rows[0]["vector"])}, rows


@contextmanager
def metered():
    """只观察真实 SDK 调用；不替换回答。用量缺失保持 null。"""
    events = []

    async def observe(original, category, *args, **kwargs):
        entry = {"category": category, "model": kwargs.get("model") or kwargs.get("body", {}).get("model"),
                 "usage": None, "success": False}
        events.append(entry)
        started = perf_counter()
        try:
            result = await original(*args, **kwargs)
            usage = result.get("usage") if isinstance(result, dict) else getattr(result, "usage", None)
            entry["usage"] = usage.model_dump() if hasattr(usage, "model_dump") else usage
            entry["success"] = True
            return result
        except Exception as exc:
            entry["error"] = error_label(exc)
            raise
        finally:
            entry["seconds"] = round(perf_counter() - started, 4)

    chat, embedding, post = AsyncCompletions.create, AsyncEmbeddings.create, AsyncOpenAI.post

    async def measured_chat(*args, **kwargs):
        return await observe(chat, "llm", *args, **kwargs)

    async def measured_embedding(*args, **kwargs):
        return await observe(embedding, "embedding", *args, **kwargs)

    async def measured_post(client, path, *args, **kwargs):
        if str(path).rstrip("/") == "/reranks":
            return await observe(post, "rerank", client, path, *args, **kwargs)
        return await post(client, path, *args, **kwargs)

    with patch.object(AsyncCompletions, "create", measured_chat), patch.object(AsyncEmbeddings, "create", measured_embedding), patch.object(AsyncOpenAI, "post", measured_post):
        yield events


def evidence(hit):
    row = hit["entity"]
    key = str(hit.get("chunk_id", hit.get("id")))
    return Evidence(chunk_id=key, evidence_id=f"E-{key}", **row)


async def candidates(query, embedder, store):
    vector = await embedder.embed([query])
    hits = store.client.search(collection_name=store.collection_name, data=vector, anns_field="vector", limit=20,
                               output_fields=["text", "source_id", "source", "locator"])[0]
    return [{"rank": rank, "distance": float(hit["distance"]), **evidence(hit).model_dump()}
            for rank, hit in enumerate(hits, 1)
            if not any(term in hit["entity"]["locator"].lower() for term in ("references", "bibliography", "参考文献"))]


class ObservedRAG(RAGPipeline):
    def __init__(self, embedder, store):
        super().__init__(embedder, store)
        self.queries, self.hits = [], {}

    async def retrieve(self, query, top_k=5):
        entry = {"query": query, "top_k": top_k, "ids": []}
        self.queries.append(entry)
        started = perf_counter()
        try:
            hits = await super().retrieve(query, top_k)
            entry["ids"] = [hit.evidence_id for hit in hits]
            self.hits.update((hit.evidence_id, hit.model_dump()) for hit in hits)
            return hits
        finally:
            entry["seconds"] = round(perf_counter() - started, 4)


async def evaluate_case(case, embedder, store, directory):
    warning_token, trace_token = warnings.set([]), tool_calls.set([])
    try:
        started = perf_counter()
        with metered() as usage:
            try:
                rows = await candidates(case["question"], embedder, store)
                base_seconds = perf_counter() - started
                a = {"case": case, "group": "A", "status": "ok", "hits": rows[:3], "usage": list(usage),
                     "base_seconds": base_seconds}
                offset = len(usage)
                ordered = await rerank(case["question"], [Evidence(**{k: v for k, v in r.items() if k not in ("rank", "distance")}) for r in rows], top_n=3)
                b = {"case": case, "group": "B", "status": "degraded" if warnings.get() else "ok",
                     "hits": [e.model_dump() for e in ordered], "usage": list(usage[offset:]),
                     "rerank_seconds": perf_counter() - started - base_seconds, "warnings": list(warnings.get() or [])}
                append(directory / "candidates.jsonl", {"id": case["id"], "candidates": rows,
                       "reranked_ids": [e.evidence_id for e in ordered]})
                append(directory / "results.jsonl", a)
                append(directory / "results.jsonl", b)
            except Exception as exc:
                for group in ("A", "B"):
                    append(directory / "results.jsonl", {"case": case, "group": group, "status": "error", "error": error_label(exc), "usage": usage})
                append(directory / "results.jsonl", {"case": case, "group": "C", "status": "error", "error": "上游检索失败，未运行 C", "usage": []})
                raise
        warnings.set([])
        tool_calls.set([])
        rag = ObservedRAG(embedder, store)
        started = perf_counter()
        with metered() as usage:
            row = {"case": case, "group": "C"}
            try:
                report = await quick_report(ResearchRequest(question=case["question"], mode="rag", use_web=False), LLMClient(), rag)
                report.warnings, report.tool_calls = list(warnings.get() or []), list(tool_calls.get() or [])
                row.update(status=report.status, report=report.model_dump())
            except Exception as exc:
                row.update(status="error", error=error_label(exc))
            row.update(seconds=round(perf_counter() - started, 4), queries=rag.queries, evidence=rag.hits,
                       usage=usage, warnings=list(warnings.get() or []), tool_calls=list(tool_calls.get() or []))
            append(directory / "results.jsonl", row)
        print(case["id"], "C", row["status"], f"{row['seconds']:.2f}s", f"queries={len(rag.queries)}", flush=True)
        if any(f"HTTP {status}" in row.get("error", "") for status in (401, 402, 403)):
            raise RuntimeError("认证或额度错误，已停止后续调用")
    finally:
        warnings.reset(warning_token)
        tool_calls.reset(trace_token)


async def run(directory, split):
    cases = load_cases()
    store = VectorStore(evaluation=True)
    try:
        config_path = directory / "config.json"
        if not config_path.exists():
            info, rows = snapshot(store, directory)
            # 检查当前 Embedding 服务与已有向量是否一致，不重嵌入整个语料。
            with metered() as initialization_usage:
                probe = (await Embedder().embed([rows[0]["text"]]))[0]
            import numpy as np
            original = np.asarray(rows[0]["vector"])
            if len(probe) != len(original):
                raise ValueError("当前向量维度与快照不同")
            similarity = float(np.dot(probe, original) / (np.linalg.norm(probe) * np.linalg.norm(original)))
            if similarity < 0.999:
                raise ValueError("当前 Embedding 输出与已有索引不一致，不能公平评测")
            config = {**info, "code_sha256": code_hash(), "cases_sha256": sha256((ROOT / "evals/paper_cases.jsonl").read_bytes()).hexdigest(),
                      "sources": SOURCES, "created_at": datetime.now(timezone.utc).isoformat(), "use_web": False, "mode": "rag",
                      "embedding_probe_cosine": similarity, "initialization_usage": initialization_usage,
                      **configuration(),
                      "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                      "git_dirty": bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()),
                      "versions": {name: version(name) for name in ("openai", "pymilvus", "docling", "tiktoken")}}
            save(config_path, config)
        else:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if code_hash() != config["code_sha256"] or sha256((ROOT / "evals/paper_cases.jsonl").read_bytes()).hexdigest() != config["cases_sha256"]:
                raise ValueError("代码或题库已变化，必须使用新的运行目录")
            if any(config[key] != value for key, value in configuration().items()):
                raise ValueError("模型配置已变化，不能混入同一轮验收")
            store.collection_name = config["collection"]
        completed = set()
        result_path = directory / "results.jsonl"
        if result_path.exists():
            completed = {r["case"]["id"] for line in result_path.read_text(encoding="utf-8").splitlines()
                         if (r := json.loads(line))["group"] == "C"}
        for case in cases:
            if case["split"] == split and case["id"] not in completed:
                await evaluate_case(case, Embedder(), store, directory)
        from evals.paper_report import write_report
        write_report(directory)
    finally:
        store.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--report", type=Path, help="仅离线汇总已有结果")
    args = parser.parse_args()
    if args.report:
        from evals.paper_report import write_report
        write_report(args.report)
        return
    directory = args.directory or ROOT / "data/eval" / datetime.now().strftime("paper-rag-%Y%m%d-%H%M%S")
    directory.mkdir(parents=True, exist_ok=True)
    print("结果目录：", directory, flush=True)
    try:
        asyncio.run(run(directory, args.split))
    except Exception as exc:
        if (directory / "results.jsonl").exists():
            from evals.paper_report import write_report
            write_report(directory)
        raise SystemExit(f"评测停止：{error_label(exc)}。已保存的失败记录不会被自动重跑覆盖。") from None


if __name__ == "__main__":
    main()
