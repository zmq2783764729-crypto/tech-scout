from fastapi import APIRouter, HTTPException

from agent.schemas import ResearchReport, ResearchRequest
from backend.services import ResearchService

router = APIRouter()
research_service = ResearchService()


@router.get("/health", tags=["health"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/api/research", response_model=ResearchReport, tags=["research"])
async def create_research(request: ResearchRequest) -> ResearchReport:
    try:
        return await research_service.run(request)
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail={"code": "AGENT_NOT_IMPLEMENTED", "message": str(exc)},
        ) from exc
