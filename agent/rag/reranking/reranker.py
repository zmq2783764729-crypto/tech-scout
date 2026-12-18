import os
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

from agent.schemas import Evidence


load_dotenv(Path(__file__).resolve().parents[3] / ".env")


async def rerank(
    query: str,
    evidence: list[Evidence],
    top_n: int = 3,
) -> list[Evidence]:
    """根据问题重排候选证据，保留原始文本、来源和页码。"""
    if not evidence or top_n <= 0:
        return []

    async with AsyncOpenAI(
        api_key=os.environ["RERANK_API_KEY"],
        base_url=os.environ["RERANK_BASE_URL"],
        timeout=30,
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

    # 模型返回排好序的 index，用它取回对应的完整证据。
    return [evidence[item["index"]] for item in result["results"]]