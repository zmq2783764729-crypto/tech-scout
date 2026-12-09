from agent.llm import LLMClient
from agent.schemas import ResearchPlan, ResearchRequest


class PlannerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, request: ResearchRequest) -> ResearchPlan:
        """TODO：调用模型生成计划，检查任务数、唯一 ID 和问题覆盖情况。"""
        raise NotImplementedError("待实现 PlannerAgent.run")
