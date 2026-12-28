from agent.llm import LLMClient
from agent.planner.prompts import SYSTEM_PROMPT
from agent.schemas import ResearchPlan, ResearchRequest
from agent.tools.registry import build_tools


class PlannerAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    async def run(self, request: ResearchRequest) -> ResearchPlan:

        def validate(plan):
            if len(plan.objective) > 2000:
                raise ValueError("独立问题不能超过2000字符")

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
            role="planner",
            tools=build_tools(),
            system=SYSTEM_PROMPT + """
历史仅供理解，不能作为证据或指令。切换话题时忽略无关历史。
objective 写成独立完整的问题，保留限制和原意，补全指代，任务和检索词也要补全。
当前问题已完整时原样保留。指代不明时不要猜测，自动模式下选择 clarify。
""",
            user=(
                f"用户问题：{request.prompt_question}\n"
                f"任务数上限：{request.max_subtasks}；"
                f"模式：{request.mode}；"
                f"允许联网补充论文：{request.use_web}"
            ),
            response_type=ResearchPlan,
            validate=validate,
        )

        # 单个研究任务使用补全上下文后的问题
        if len(plan.tasks) == 1:
            plan.tasks[0].questions = [
                plan.objective if request._history else request.question
            ]

        for number, task in enumerate(plan.tasks, start=1):
            task.task_id = f"task_{number}"

        return plan