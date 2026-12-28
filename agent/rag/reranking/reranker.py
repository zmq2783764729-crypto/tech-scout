import os
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, AsyncOpenAI

from agent.schemas import Evidence
from agent.runtime import warn
from agent.telemetry import record_usage, span


load_dotenv(Path(__file__).resolve().parents[3] / ".env")


async def rerank(
    query: str,
    evidence: list[Evidence],
    top_n: int = 3,
) -> list[Evidence]:
    """根据问题重排候选证据，保留原始文本、来源和页码。"""
    if not evidence or top_n <= 0:
        return []

    try:
        with span("rerank", "generation", model=os.getenv("RERANK_MODEL", ""), items=len(evidence)) as step:
            return await _rerank(query, evidence, min(top_n, len(evidence)), step)
    except (APIError, ValueError, KeyError, TypeError, IndexError):
        warn("重排序服务未完成，本次使用向量检索顺序。")
        return evidence[:top_n]


async def _rerank(query, evidence, top_n, step):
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
    indices = [item["index"] for item in result["results"]]
    if len(indices) != top_n or len(set(indices)) != len(indices) or any(
        type(index) is not int or not 0 <= index < len(evidence) for index in indices
    ):
        raise ValueError("重排响应的文档序号无效")
    return [evidence[index] for index in indices]
