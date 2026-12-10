import asyncio
import json

from pydantic import BaseModel

from agent.llm import LLMClient
from agent.rag.embedding.embedder import Embedder
from agent.rag.pipeline import RAGPipeline
from agent.rag.storage.vector_store import VectorStore
from agent.researcher.prompts import SYSTEM_PROMPT
from agent.researcher.rag.query import build_queries
from agent.schemas import Evidence, Finding, ResearchResult, ResearchTask


class ResearchNotes(BaseModel):
    """模型负责生成的内容；原始证据由程序保存。"""

    findings: list[Finding]
    missing_information: list[str]


class ResearcherAgent:
    def __init__(self, llm: LLMClient, rag: RAGPipeline):
        self.llm = llm
        self.rag = rag

    async def run(self, task: ResearchTask) -> ResearchResult:
        # 1. 整理查询词，逐条检索，并用证据 ID 去重。
        queries = build_queries(task)
        evidence_by_id: dict[str, Evidence] = {}

        for query in queries:
            search_results = await self.rag.retrieve(query, top_k=3)

            for evidence in search_results:
                evidence_by_id[evidence.evidence_id] = evidence

        evidence_list = list(evidence_by_id.values())

        # 2. 没有命中资料时，直接记录尚未解决的问题。
        if not evidence_list:
            return ResearchResult(
                task_id=task.task_id,
                missing_information=task.questions,
            )

        # 3. 把任务和实际检索到的证据交给模型。
        user_prompt = json.dumps(
            {
                "task": task.model_dump(),
                "evidence": [item.model_dump() for item in evidence_list],
            },
            ensure_ascii=False,
            indent=2,
        )

        model_result = await self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            response_type=ResearchNotes,
        )
        notes = ResearchNotes.model_validate(model_result)

        # 4. 检查发现是否有内容，引用是否来自本次检索。
        for finding in notes.findings:
            if not finding.claim.strip():
                raise ValueError("研究发现不能为空")

            for evidence_id in finding.evidence_ids:
                if evidence_id not in evidence_by_id:
                    raise ValueError(f"引用了不存在的证据：{evidence_id}")

        if not notes.findings and not notes.missing_information:
            notes.missing_information = task.questions.copy()

        # 5. 使用真实的任务编号和原始证据，组装研究结果。
        return ResearchResult(
            task_id=task.task_id,
            findings=notes.findings,
            evidence=evidence_list,
            missing_information=notes.missing_information,
        )


if __name__ == "__main__":
    async def main():
        task = ResearchTask(
            task_id="task_1",
            topic="个人 API 项目的耗时任务处理",
            questions=[
                "接口遇到耗时任务应该如何处理？",
                "用户如何查询任务状态？",
                "后台任务失败后应该如何重试？",
            ],
            queries=[
                "API 耗时任务 后台执行 任务编号 状态查询",
                "后台任务失败 重试策略",
            ],
        )

        store = VectorStore()

        try:
            rag = RAGPipeline(Embedder(), store)
            researcher = ResearcherAgent(LLMClient(), rag)

            result = await researcher.run(task)
            print(result.model_dump_json(indent=2))
        finally:
            store.client.close()

    asyncio.run(main())