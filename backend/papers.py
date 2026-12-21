"""论文搜索与入库接口；复用本地导入的去重、解析、向量化和 Milvus 写入。"""

import asyncio

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from agent.tools.papers import Paper, PaperError, download_pdf, search_papers, validate_id
from backend import knowledge

router = APIRouter(prefix="/api/knowledge/papers", tags=["papers"])


class PaperImport(BaseModel):
    paper_id: str = Field(min_length=1, max_length=80)


def saved_paper(paper: Paper) -> dict | None:
    """按带版本的 ID 去重；原文件或向量模型变化时交给已有导入逻辑处理。"""
    filename = f"arxiv-{validate_id(paper.paper_id).replace('/', '_')}.pdf"
    path = knowledge.RAW_ROOT / filename
    with knowledge.IMPORT_LOCK:
        record = knowledge.read_manifest().get(filename.casefold())
        if path.is_file() and not path.is_symlink() and record:
            info = knowledge.document_info(path, record)
            if info["status"] == "indexed":
                return {"document": info, "duplicate": True, "paper": paper.model_dump()}
    return None


def save_paper(paper: Paper, content: bytes) -> dict:
    filename = f"arxiv-{validate_id(paper.paper_id).replace('/', '_')}.pdf"
    result = knowledge.import_document(filename, content)
    with knowledge.IMPORT_LOCK:
        records = knowledge.read_manifest()
        records[filename.casefold()]["paper"] = paper.model_dump()
        knowledge.write_manifest(records)
        result["document"] = knowledge.document_info(knowledge.RAW_ROOT / filename, records[filename.casefold()])
    return {**result, "paper": paper.model_dump()}


async def import_paper(paper: Paper) -> dict:
    existing = await asyncio.to_thread(saved_paper, paper)
    if existing:
        return existing
    content = await download_pdf(paper.paper_id)
    return await asyncio.to_thread(save_paper, paper, content)


async def import_by_id(paper_id: str) -> dict:
    """导入模型或用户选定的论文；不再固定选择检索结果的第一篇。"""
    validate_id(paper_id)
    papers = await search_papers(paper_id, limit=1)
    if not papers:
        raise HTTPException(404, "未找到该 arXiv 论文。")
    return await import_paper(papers[0])


@router.get("/search")
async def search(query: str = Query(min_length=1, max_length=300), limit: int = Query(default=5, ge=1, le=5)):
    try:
        return {"papers": [paper.model_dump() for paper in await search_papers(query, limit)]}
    except PaperError as exc:
        raise HTTPException(503, str(exc)) from None


@router.post("/import")
async def ingest(request: PaperImport):
    try:
        validate_id(request.paper_id)
    except PaperError as exc:
        raise HTTPException(400, str(exc)) from None
    try:
        return await import_by_id(request.paper_id)
    except PaperError as exc:
        raise HTTPException(503, str(exc)) from None
