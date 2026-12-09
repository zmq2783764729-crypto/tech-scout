from agent.llm import LLMClient
from agent.rag.pipeline import RAGPipeline
from agent.schemas import ResearchResult, ResearchTask


class ResearcherAgent:
    def __init__(self, llm: LLMClient, rag: RAGPipeline):
        self.llm = llm
        self.rag = rag

    async def run(self, task: ResearchTask) -> ResearchResult:
        """TODO：查询改写 → 检索 → 去重 → 证据整理 → 结构化发现。

        引用 ID 必须来自本次检索结果；本地检索为空时允许返回无发现与缺口。
        第二阶段再接入可选的网页搜索工具。
        """
        raise NotImplementedError("待实现 ResearcherAgent.run")
