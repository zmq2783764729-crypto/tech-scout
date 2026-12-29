import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI

from agent.rag.reranking.adaptive import DEFAULT_K, MAX_K, choose_k, token_lengths
from agent.schemas import Evidence
from agent.runtime import warn
from agent.telemetry import record_usage, span


load_dotenv(Path(__file__).resolve().parents[3] / ".env")


async def rerank(query: str, evidence: list[Evidence], top_n: int | None = None) -> list[Evidence]:
    """省略数量时自适应选择。显式 top_n 保留固定数量语义。"""
    if not evidence or (top_n is not None and top_n <= 0):
        return []
    if top_n is None and os.getenv("RAG_ADAPTIVE_TOP_K", "true").strip().lower() == "false":
        top_n = DEFAULT_K

    with span("rerank", "generation", model=os.getenv("RERANK_MODEL", ""), items=len(evidence)) as step:
        try:
            return await _rerank(query, evidence, top_n, step)
        except (APIError, ValueError, KeyError, TypeError, IndexError) as exc:
            step["error"] = type(exc).__name__
            warn("重排序服务未完成，本次使用向量检索顺序。")
            if top_n is None:
                return await adaptive_prefix(evidence[:DEFAULT_K], [], step, fallback=True)
            step.update(selected=min(len(evidence), top_n), selection="fallback")
            return evidence[:top_n]


async def adaptive_prefix(ranked, scores, step, fallback=False):
    lengths = await asyncio.to_thread(token_lengths, [item.text for item in ranked])
    k, reason = choose_k(scores, lengths)
    step.update(selected=k, selection="fallback" if fallback else reason, evidence_tokens=sum(lengths[:k]))
    return ranked[:k]


async def _rerank(query, evidence, top_n, step=None):
    step = step if step is not None else {"name": "rerank"}
    limit = min(len(evidence), MAX_K if top_n is None else top_n)
    ranked, scores = await rank_candidates(query, evidence, limit, step)
    if top_n is None:
        return await adaptive_prefix(ranked, scores, step)
    step.update(selected=len(ranked), selection="fixed")
    return ranked


async def rank_candidates(query, evidence, top_n, step):
    """一次重排同时返回原始证据和对应分数，供在线截断和离线对照共用。"""
    async with AsyncOpenAI(
        api_key=os.environ["RERANK_API_KEY"],
        base_url=os.environ["RERANK_BASE_URL"],
        timeout=30,
        max_retries=0,
    ) as client:
        result = await client.post(
            "/reranks",
            body={
                "model": os.environ["RERANK_MODEL"],
                "query": query,
                "documents": [item.text for item in evidence],
                "top_n": min(top_n, len(evidence)),
            },
            cast_to=object,
        )

    record_usage(step, result.get("usage") if isinstance(result, dict) else None)
    rows = result["results"]
    indices = [item["index"] for item in rows]
    if len(indices) != top_n or len(set(indices)) != len(indices) or any(
        type(index) is not int or not 0 <= index < len(evidence) for index in indices
    ):
        raise ValueError("重排响应的文档序号无效")
    return [evidence[index] for index in indices], [row.get("relevance_score", row.get("score")) for row in rows]
