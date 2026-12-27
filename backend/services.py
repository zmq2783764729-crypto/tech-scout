from agent.orchestrator import run_research
from agent.schemas import ResearchReport, ResearchRequest
from backend.router.papers import import_by_id


class ResearchService:
    """后端与 Agent 的唯一连接点；后续在这里加任务存储与进度推送。"""

    async def run(self, request: ResearchRequest) -> ResearchReport:
        return await run_research(request, paper_importer=import_by_id)
