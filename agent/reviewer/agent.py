from agent.llm import LLMClient
from agent.rag.pipeline import RAGPipeline
from agent.schemas import ResearchPlan, ResearchResult, ReviewFeedback


class ReviewerAgent:
    def __init__(self, llm: LLMClient, rag: RAGPipeline):
        self.llm = llm
        self.rag = rag

    async def run(
        self, plan: ResearchPlan, results: list[ResearchResult]
    ) -> ReviewFeedback:
        """TODO：代码先校验引用 ID，再调用模型审核覆盖度与证据支持关系。"""
        raise NotImplementedError("待实现 ReviewerAgent.run")
