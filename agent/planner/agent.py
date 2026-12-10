import asyncio

from agent.llm import LLMClient
from agent.planner.prompts import SYSTEM_PROMPT
from agent.schemas import ResearchPlan, ResearchRequest


class PlannerAgent:
    """根据用户问题生成研究计划。"""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, request: ResearchRequest) -> ResearchPlan:
        # 将这次研究的问题和任务数量限制交给模型。
        user_prompt = (
            f"用户问题：{request.question}\n"
            f"最多拆分为 {request.max_subtasks} 个研究任务。"
        )

        # 调用共用的模型客户端，要求返回 ResearchPlan 结构。
        model_result = await self.llm.generate(
            system=SYSTEM_PROMPT,
            user=user_prompt,
            response_type=ResearchPlan,
        )

        # 明确返回值的类型，方便后面访问 tasks、outline 等字段。
        plan = ResearchPlan.model_validate(model_result)

        # 提示词中的限制还需要由代码检查。
        if len(plan.tasks) > request.max_subtasks:
            raise ValueError(
                f"研究任务数量超限：最多允许 {request.max_subtasks} 个，"
                f"模型实际生成了 {len(plan.tasks)} 个"
            )

        # 收集必须有内容的文本，避免模型返回空字符串。
        required_texts = [plan.objective] + plan.outline

        for task_number, task in enumerate(plan.tasks, start=1):
            # 由代码统一编号，保证同一份计划中的任务 ID 唯一。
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
            question="研究 FastAPI 和 Django 在个人后端项目中的选型。",
            max_subtasks=3,
        )

        llm = LLMClient()
        planner = PlannerAgent(llm)

        research_plan = await planner.run(request)

        print(research_plan.model_dump_json(indent=2))

    asyncio.run(main())