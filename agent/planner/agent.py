import asyncio

from agent.llm import LLMClient
from agent.planner.prompts import SYSTEM_PROMPT
from agent.schemas import ResearchPlan, ResearchRequest


class PlannerAgent:
    """根据用户问题生成范围明确的研究计划。"""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, request: ResearchRequest) -> ResearchPlan:
        user_prompt = (
            f"用户问题：{request.question}\n"
            f"最多允许 {request.max_subtasks} 个研究任务，"
            "请根据实际需要决定数量。"
        )

        model_result = await self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            response_type=ResearchPlan,
        )

        plan = ResearchPlan.model_validate(model_result)

        # 任务数量上限由代码检查。
        if len(plan.tasks) > request.max_subtasks:
            raise ValueError(
                f"研究任务数量超限：最多允许 {request.max_subtasks} 个，"
                f"模型实际生成了 {len(plan.tasks)} 个"
            )

        # 只有一个任务时，直接使用用户原问题，防止扩展调查范围。
        if len(plan.tasks) == 1:
            plan.tasks[0].questions = [request.question]

        required_texts = [plan.objective, *plan.outline]

        for task_number, task in enumerate(plan.tasks, start=1):
            # 任务编号统一由代码生成。
            task.task_id = f"task_{task_number}"

            required_texts.append(task.topic)
            required_texts.extend(task.questions)
            required_texts.extend(task.queries)

        if any(not text.strip() for text in required_texts):
            raise ValueError("研究计划中存在空白内容，请重新生成")

        return plan


if __name__ == "__main__":
    async def main():
        request = ResearchRequest(
            question="松果 v2 的导出任务已经提交，我应该调用哪个接口跟踪它的进度？",
            max_subtasks=3,
        )

        planner = PlannerAgent(LLMClient())
        plan = await planner.run(request)

        print(plan.model_dump_json(indent=2))

    asyncio.run(main())