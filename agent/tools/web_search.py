from typing import Protocol

from agent.schemas import Document


class WebSearch(Protocol):
    async def search(self, query: str, limit: int = 3) -> list[Document]:
        """TODO：返回正文、URL 和来源 ID；只有搜索摘要时明确标记证据范围。"""
        ...
