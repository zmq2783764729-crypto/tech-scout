from functools import partial

from agent.orchestrator import run_research
from agent.schemas import ResearchReport, ResearchRequest
from backend.router.papers import import_by_id


class ResearchService:
    """连接后端与Agent工作流"""

    async def run(
        self,
        request: ResearchRequest,
    ) -> ResearchReport:

        user_id = request._user_id
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("研究请求必须绑定登录用户")

        return await run_research(
            request,
            paper_importer=partial(import_by_id, user_id=user_id),
        )
