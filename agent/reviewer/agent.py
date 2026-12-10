import asyncio
import json

from agent.llm import LLMClient
from agent.reviewer.prompts import SYSTEM_PROMPT
from agent.schemas import (
    Evidence,
    Finding,
    ResearchPlan,
    ResearchResult,
    ResearchTask,
    ReviewFeedback,
)


class ReviewerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(
        self,
        plan: ResearchPlan,
        results: list[ResearchResult],
        *,
        can_retry: bool = True,
    ) -> ReviewFeedback:
        # 1. 确保每个计划任务都有且只有一份研究结果。
        task_ids = {task.task_id for task in plan.tasks}
        result_ids = [result.task_id for result in results]

        if len(task_ids) != len(plan.tasks):
            raise ValueError("研究计划中存在重复的任务 ID")

        if len(result_ids) != len(set(result_ids)):
            raise ValueError("同一个任务返回了多份研究结果")

        if set(result_ids) != task_ids:
            raise ValueError("研究结果与计划不匹配：存在缺失或未知的任务")

        # 2. 检查每条发现引用的证据是否在该任务的结果中。
        for result in results:
            evidence_ids = {item.evidence_id for item in result.evidence}

            for finding in result.findings:
                if not finding.claim.strip():
                    raise ValueError("研究发现不能为空")

                for evidence_id in finding.evidence_ids:
                    if evidence_id not in evidence_ids:
                        raise ValueError(
                            f"{result.task_id} 引用了不存在的证据：{evidence_id}"
                        )

        # 3. 让模型审核结论与原文的关系，以及问题是否得到回答。
        user_prompt = json.dumps(
            {
                "plan": plan.model_dump(),
                "results": [result.model_dump() for result in results],
            },
            ensure_ascii=False,
            indent=2,
        )

        model_result = await self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            response_type=ReviewFeedback,
        )
        review = ReviewFeedback.model_validate(model_result)

        # 4. 检查审核决定与其字段是否一致。
        for task_id in review.retry_task_ids:
            if task_id not in task_ids:
                raise ValueError(f"审核结果包含未知的重查任务：{task_id}")

        if review.decision == "research_again":
            if not review.retry_task_ids:
                raise ValueError("要求补查时，必须指定需要重查的任务")
        elif review.retry_task_ids:
            raise ValueError("只有 research_again 才能携带重查任务")

        if review.decision == "pass":
            if review.missing_points:
                raise ValueError("存在审核缺口时，不能判定为通过")

            for result in results:
                if not result.findings or result.missing_information:
                    raise ValueError("研究任务仍未完成，不能判定为通过")
        elif not any(point.strip() for point in review.missing_points):
            raise ValueError("未通过审核时，必须说明具体缺口")

        # 5. 是否允许继续补查，由程序控制。
        if review.decision == "research_again" and not can_retry:
            review.decision = "insufficient"
            review.retry_task_ids = []
            review.notes.append("当前不允许继续补查，保留证据不足状态。")

        return review


if __name__ == "__main__":
    async def main():
        plan = ResearchPlan(
            objective="研究耗时任务的处理和失败重试策略",
            tasks=[
                ResearchTask(
                    task_id="task_1",
                    topic="耗时任务处理",
                    questions=["耗时任务如何执行，失败后如何重试？"],
                    queries=["耗时任务 后台执行 失败重试"],
                )
            ],
            outline=["任务处理方式", "失败重试策略"],
        )

        # 手工构造一段演示资料，用来单独验证审核能力。
        evidence = Evidence(
            evidence_id="E-demo-1",
            chunk_id="demo-1",
            source_id="demo",
            source="demo.md",
            locator="演示片段",
            text="耗时任务交给后台执行，接口先返回任务编号。",
        )

        # 故意写入原文没有提到的工具和重试次数。
        result = ResearchResult(
            task_id="task_1",
            findings=[
                Finding(
                    claim="项目必须使用 Celery，任务失败后自动重试 3 次。",
                    evidence_ids=["E-demo-1"],
                )
            ],
            evidence=[evidence],
        )

        reviewer = ReviewerAgent(LLMClient())
        review = await reviewer.run(plan, [result])

        print(review.model_dump_json(indent=2))

    asyncio.run(main())