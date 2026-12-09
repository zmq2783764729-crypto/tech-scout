"""编排入口。四个角色的具体逻辑在各自文件夹中实现。"""

from agent.schemas import ResearchReport, ResearchRequest


async def run_research(request: ResearchRequest) -> ResearchReport:
    """TODO：用一个小型 LangGraph 串联以下流程。

    1. Planner 产出计划，并限制实际子任务数不超过 request.max_subtasks。
    2. 用 asyncio.gather + Semaphore 并发调用 Researcher（最多 3 个）。
    3. Reviewer 检查结论、引用及证据缺口。
    4. 有剩余轮次时，仅重做 retry_task_ids 对应的子任务；按 task_id 替换结果。
    5. Writer 输出报告；证据仍不足时保留不足状态与限制说明。

    研究轮次上限、重试任务 ID 与引用有效性由代码校验，不能只依赖提示词。
    """
    raise NotImplementedError(
        "Agent 流程尚未接入：请按 docs/project_design.md 实现 RAG 与四个 Agent。"
    )
