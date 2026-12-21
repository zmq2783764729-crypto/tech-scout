from agent.llm import LLMClient
from agent.planner.prompts import SYSTEM_PROMPT
from agent.schemas import ResearchPlan, ResearchRequest
from agent.tools.registry import build_tools


class PlannerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, request: ResearchRequest) -> ResearchPlan:
        def validate(plan):
            if not plan.objective.strip() or len(plan.tasks) > request.max_subtasks:
                raise ValueError("研究目标不能为空，任务数不能超过用户上限")
            if request.mode == "research" and plan.route != "research":
                raise ValueError("用户选择深入研究，必须返回 research 路线及完整计划")
            if request.mode == "rag" and plan.route != "rag":
                raise ValueError("用户选择快速回答，必须返回 rag 路线")
            if request.mode == "direct" and plan.route != "direct":
                raise ValueError("用户选择通用回答，必须返回 direct 路线")
            texts = [*plan.outline]
            for task in plan.tasks:
                texts.extend([task.topic, *task.questions, *task.queries])
            if any(not text.strip() for text in texts):
                raise ValueError("任务内容和查询词不能为空")

        plan = await self.llm.generate(
            role="planner", tools=build_tools(), system=SYSTEM_PROMPT,
            user=(f"用户问题：{request.question}\n任务数上限：{request.max_subtasks}；"
                  f"模式：{request.mode}；允许联网补充论文：{request.use_web}"),
            response_type=ResearchPlan, validate=validate,
        )
        if len(plan.tasks) == 1:
            plan.tasks[0].questions = [request.question]
        for number, task in enumerate(plan.tasks, start=1):
            task.task_id = f"task_{number}"
        return plan
