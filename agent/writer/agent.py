import json

from pydantic import BaseModel, Field

from agent.llm import LLMClient
from agent.schemas import (
    Evidence,
    Finding,
    ResearchPlan,
    ResearchReport,
    ResearchRequest,
    ResearchResult,
    ResearchTask,
    ReviewFeedback,
)
from agent.writer.prompts import SYSTEM_PROMPT
from agent.tools.registry import build_tools


class ReportSection(BaseModel):
    title: str
    findings: list[Finding] = Field(min_length=1)


class ReportDraft(BaseModel):
    """模型组织报告内容，程序负责生成 Markdown 和来源清单。"""

    sections: list[ReportSection]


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
        if review.decision == "research_again":
            raise ValueError("还有待补查任务，请先完成补查或取得最终审核意见")

        # 1. 收集真实证据，并保留研究过程中的全部缺口。
        evidence_by_id: dict[str, Evidence] = {}
        limitations = review.missing_points.copy()

        for result in results:
            limitations.extend(result.missing_information)

            for evidence in result.evidence:
                evidence_id = evidence.evidence_id
                if evidence_id in evidence_by_id:
                    if evidence_by_id[evidence_id] != evidence:
                        raise ValueError(f"同一证据 ID 对应了不同内容：{evidence_id}")

                evidence_by_id[evidence_id] = evidence

        limitations = list(dict.fromkeys(limitations))

        if review.decision == "pass":
            if limitations or not results or any(not item.findings for item in results):
                raise ValueError("研究仍有缺口，不能生成已完成的报告")
        elif not limitations:
            limitations.append("现有资料不足以支持完整结论。")

        # 2. 让模型组织报告小节。
        user_prompt = json.dumps(
            {
                "question": request.question,
                "plan": plan.model_dump(),
                "results": [result.model_dump() for result in results],
                "review": review.model_dump(),
            },
            ensure_ascii=False,
            indent=2,
        )

        def validate(draft):
            if review.decision == "pass" and not draft.sections:
                raise ValueError("审核通过的报告不能没有结论")
            for section in draft.sections:
                if not section.title.strip():
                    raise ValueError("报告小节标题不能为空")
                for finding in section.findings:
                    if not finding.claim.strip():
                        raise ValueError("报告结论不能为空")
                    unknown = set(finding.evidence_ids) - evidence_by_id.keys()
                    if unknown:
                        raise ValueError(f"报告引用了不存在的证据：{sorted(unknown)}")

        model_result = await self.llm.generate(
            role="writer", tools=build_tools(evidence=evidence_by_id), system=SYSTEM_PROMPT,
            user=user_prompt,
            response_type=ReportDraft, validate=validate,
        )
        draft = ReportDraft.model_validate(model_result)

        # 3. 检查引用，把结构化小节转换成 Markdown。
        report_parts = ["# 技术研究报告", f"研究问题：{request.question}"]
        used_evidence: dict[str, Evidence] = {}

        if review.decision == "insufficient":
            report_parts.append("> 证据不足，以下为部分研究结果。")

        if not draft.sections:
            report_parts.append("现有资料尚不能形成可确认的研究结论。")

        for section in draft.sections:
            report_parts.append(f"## {section.title}")

            for finding in section.findings:
                for evidence_id in finding.evidence_ids:
                    used_evidence[evidence_id] = evidence_by_id[evidence_id]

                citations = " ".join(
                    f"[{evidence_id}]" for evidence_id in finding.evidence_ids
                )
                report_parts.append(f"- {finding.claim} {citations}")

        # 4. 由程序追加缺口、审核备注和真实来源。
        if limitations:
            report_parts.append("## 限制与待解决问题")
            report_parts.extend(f"- {item}" for item in limitations)

        if review.notes:
            report_parts.append("## 审核备注")
            report_parts.extend(f"- {note}" for note in review.notes)

        if used_evidence:
            report_parts.append("## 资料来源")
            for evidence in used_evidence.values():
                report_parts.append(
                    f"- [{evidence.evidence_id}] "
                    f"{evidence.source}（{evidence.locator}）"
                )

        return ResearchReport(
            question=request.question,
            status=(
                "completed"
                if review.decision == "pass"
                else "insufficient_evidence"
            ),
            markdown="\n\n".join(report_parts),
            evidence=list(used_evidence.values()),
            limitations=limitations,
        )
