"""已登录用户搜索 arXiv 论文，网页和 Agent 共用私人入库逻辑。"""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from backend.observability import observe
from agent.telemetry import span
from pydantic import BaseModel, Field

from agent.tools.papers import PaperError, download_pdf, search_papers, validate_id
from backend.router import knowledge
from backend.router.auth import get_current_user_id

router = APIRouter(prefix="/api/knowledge/papers", tags=["papers"])


class PaperImport(BaseModel):
    paper_id: str = Field(min_length=1, max_length=80)


async def import_by_id(paper_id: str, *, user_id: int) -> dict:
    """先按版本和用户查重，再按需下载。"""
    if type(user_id) is not int or user_id <= 0:
        raise ValueError("论文导入必须绑定登录用户")
    validate_id(paper_id)
    with span("arxiv.lookup"):
        papers = await search_papers(paper_id, limit=1)
    if not papers:
        raise HTTPException(404, "未找到该 arXiv 论文")

    paper = papers[0]
    filename = f"arxiv-{validate_id(paper.paper_id).replace('/', '_')}.pdf"
    existing = await asyncio.to_thread(knowledge.indexed_paper, user_id, filename, paper.paper_id)
    if existing:
        return {"document": existing, "duplicate": True, "paper": paper.model_dump()}

    with span("arxiv.download"):
        content = await download_pdf(paper.paper_id)
    result = await asyncio.to_thread(
        knowledge.import_private, user_id, filename, content, paper.model_dump()
    )
    return {**result, "paper": paper.model_dump()}


@router.get("/search", dependencies=[Depends(get_current_user_id)])
async def search(
    query: str = Query(min_length=1, max_length=300),
    limit: int = Query(default=5, ge=1, le=5),
):
    try:
        return {"papers": [paper.model_dump() for paper in await search_papers(query, limit)]}
    except PaperError as exc:
        raise HTTPException(503, str(exc)) from None


@router.post("/me/import")
async def ingest_private(request: PaperImport, response: Response, user_id: int = Depends(get_current_user_id)):
    async with observe(user_id, "paper_import", response) as trace:
        try:
            validate_id(request.paper_id)
        except PaperError as exc:
            raise HTTPException(400, str(exc)) from None
        try:
            result = await import_by_id(request.paper_id, user_id=user_id)
        except PaperError as exc:
            raise HTTPException(503, str(exc)) from None
        trace.root["outcome"] = "duplicate" if result["duplicate"] else "indexed"
        return result
