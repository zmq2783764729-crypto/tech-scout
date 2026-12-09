from agent.llm import LLMClient
from agent.schemas import (
    ResearchPlan,
    ResearchReport,
    ResearchRequest,
    ResearchResult,
    ReviewFeedback,
)


class WriterAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(
        self,
        request: ResearchRequest,
        plan: ResearchPlan,
        results: list[ResearchResult],
        review: ReviewFeedback,
    ) -> ResearchReport:
        """TODO：生成 Markdown，校验引用，再按审核结果设置报告状态。"""
        raise NotImplementedError("待实现 WriterAgent.run")
