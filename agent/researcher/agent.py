import json

from pydantic import BaseModel

from agent.llm import LLMClient
from agent.researcher.prompts import SYSTEM_PROMPT
from agent.schemas import Finding, ResearchResult, ResearchTask
from agent.tools.registry import build_tools


class ResearchNotes(BaseModel):
    findings: list[Finding]
    missing_information: list[str]


class ResearcherAgent:
    def __init__(self, llm: LLMClient, rag, *, use_web=False, paper_importer=None, paper_budget=None):
        self.llm, self.rag = llm, rag
        self.tool_options = dict(use_web=use_web, paper_importer=paper_importer, paper_budget=paper_budget)

    async def run(self, task: ResearchTask) -> ResearchResult:
        # 不预先检索；把工具交给模型，由模型决定调用顺序和查询词。
        tools = build_tools(rag=self.rag, **self.tool_options)
        knowledge = tools.knowledge

        def validate(notes):
            if not knowledge.retrieved:
                raise ValueError("请先调用 retrieve_knowledge 查询真实资料，再生成最终结论")
            for finding in notes.findings:
                if not finding.claim.strip():
                    raise ValueError("研究发现不能为空")
                unknown = set(finding.evidence_ids) - knowledge.evidence.keys()
                if unknown:
                    raise ValueError(f"引用了不存在的证据：{sorted(unknown)}")

        notes = await self.llm.generate(
            role="researcher", tools=tools, system=SYSTEM_PROMPT,
            user=json.dumps({"task": task.model_dump(), "allow_web": self.tool_options["use_web"]}, ensure_ascii=False),
            response_type=ResearchNotes, validate=validate,
        )
        if not notes.findings and not notes.missing_information:
            notes.missing_information = task.questions.copy()
        return ResearchResult(task_id=task.task_id, findings=notes.findings,
                              evidence=list(knowledge.evidence.values()), missing_information=notes.missing_information)
