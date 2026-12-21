"""快速路线：单次检索与答案生成，复用研究结论的结构及引用校验。"""

from agent.llm import LLMClient
from agent.researcher.agent import ResearcherAgent
from agent.schemas import ResearchReport, ResearchRequest, ResearchTask


async def quick_report(request, llm, rag, **tool_options) -> ResearchReport:
    task = ResearchTask(task_id="task_1", topic=request.question,
                        questions=[request.question], queries=[request.question])
    result = await ResearcherAgent(llm, rag, **tool_options).run(task)
    used = {key for finding in result.findings for key in finding.evidence_ids}
    evidence = [item for item in result.evidence if item.evidence_id in used]
    parts = ["# 技术研究报告", f"研究问题：{request.question}"]
    for finding in result.findings:
        citations = " ".join(f"[{key}]" for key in finding.evidence_ids)
        parts.append(f"- {finding.claim} {citations}")
    if not result.findings:
        parts.append("现有资料尚不能形成可确认的回答。")
    if result.missing_information:
        parts.extend(["## 限制与待解决问题", *[f"- {item}" for item in result.missing_information]])
    if evidence:
        parts.extend(["## 资料来源", *[
            f"- [{item.evidence_id}] {item.source}（{item.locator}）" for item in evidence]])
    return ResearchReport(
        question=request.question, route="rag",
        status="completed" if result.findings and not result.missing_information else "insufficient_evidence",
        markdown="\n\n".join(parts), evidence=evidence, limitations=result.missing_information,
    )


async def answer(query, rag) -> str:
    report = await quick_report(ResearchRequest(question=query), LLMClient(), rag)
    body = report.markdown.partition("\n\n## 资料来源\n")[0]
    sources = "\n".join(f"[{item.evidence_id}] {item.source} {item.locator}" for item in report.evidence)
    return f"{body}\n\n本次检索资料：\n{sources}"
