from typing import Protocol

from agent.schemas import Evidence


class Reranker(Protocol):
    async def rerank(
        self, query: str, evidence: list[Evidence], top_n: int = 5
    ) -> list[Evidence]:
        """TODO：只重排已召回证据；第一版可以不启用。"""
        ...
