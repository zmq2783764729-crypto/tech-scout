import asyncio
import re

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from agent.llm import LLMClient
from agent.direct import answer_direct
from agent.planner.agent import PlannerAgent
from agent.rag.answer import quick_report
from agent.runtime import tool_calls, warnings
from agent.telemetry import set_route, span
from agent.rag.embedding.embedder import Embedder
from agent.rag.pipeline import RAGPipeline
from agent.rag.storage.vector_store import VectorStore
from agent.researcher.agent import ResearcherAgent
from agent.reviewer.agent import ReviewerAgent
from agent.schemas import (
    ResearchPlan, ResearchReport, ResearchRequest,
    ResearchResult, ResearchTask, ReviewFeedback,
)
from agent.writer.agent import WriterAgent


class ResearchState(TypedDict, total=False):
    """一次研究过程中，各节点共享的数据。"""

    plan: ResearchPlan
    results: dict[str, ResearchResult]
    review: ReviewFeedback
    report: ResearchReport
    retry_round: int


def build_retry_task(
    task: ResearchTask,
    review: ReviewFeedback,
    previous_result: ResearchResult,
) -> ResearchTask:
    """保留原任务，把审核缺口加入本次补查。"""
    gaps = []

    for point in review.missing_points:
        mentioned_ids = re.findall(r"task_\d+", point)
        if not mentioned_ids or task.task_id in mentioned_ids:
            gaps.append(point)

    if not gaps:
        gaps = previous_result.missing_information or task.questions

    feedback = "；".join(gaps)

    # 复制任务，避免修改最初的研究计划。
    retry_task = task.model_copy(deep=True)
    retry_task.questions = [*task.questions, f"补充核对：{feedback}"]

    # 新查询放在最前面，确保能进入最多三条的查询列表。
    retry_task.queries = [f"{task.topic} {feedback}", *task.queries]

    return retry_task


def build_graph(request: ResearchRequest, llm: LLMClient, rag: RAGPipeline, plan=None, paper_importer=None):
    planner = PlannerAgent(llm)
    tool_options = dict(use_web=request.use_web, paper_importer=paper_importer,
                        paper_budget={"remaining": 1, "lock": asyncio.Lock()})
    researcher = ResearcherAgent(llm, rag, **tool_options)
    reviewer = ReviewerAgent(llm)
    writer = WriterAgent(llm)

    semaphore = asyncio.Semaphore(3)

    async def planner_node(state: ResearchState):
        return {"plan": plan if plan is not None else await planner.run(request)}

    async def research_one(task: ResearchTask, number: int, retry: int):
        async with semaphore:
            with span("researcher", "agent", task=number, retry=retry):
                return await researcher.run(task)

    async def researcher_node(state: ResearchState):
        tasks = state["plan"].tasks
        numbers = {task.task_id: i for i, task in enumerate(tasks, 1)}
        retry_round = state["retry_round"]
        review = state.get("review")

        # 首次研究全部任务；补查只处理审核指定的任务。
        if review is not None and review.decision == "research_again":
            retry_ids = set(review.retry_task_ids)
            tasks = [
                build_retry_task(task, review, state["results"][task.task_id])
                for task in tasks
                if task.task_id in retry_ids
            ]
            retry_round += 1

        # 同时最多执行三个任务；失败时取消并等待其他任务退出。
        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(research_one(task, numbers[task.task_id], retry_round))
                for task in tasks
            ]

        # 补查结果替换同一个任务的旧结果，其他任务继续保留。
        results = state["results"].copy()
        for job in jobs:
            result = job.result()
            results[result.task_id] = result

        return {"results": results, "retry_round": retry_round}

    async def reviewer_node(state: ResearchState):
        with span("reviewer", "agent", retry=state["retry_round"]) as step:
            review = await reviewer.run(
                state["plan"],
                list(state["results"].values()),
                can_retry=state["retry_round"] < request.max_review_rounds,
            )
            step["decision"] = review.decision
        return {"review": review}

    def route_after_review(state: ResearchState):
        if state["review"].decision == "research_again":
            return "researcher"
        return "writer"

    async def writer_node(state: ResearchState):
        with span("writer", "agent"):
            report = await writer.run(
                request,
                state["plan"],
                list(state["results"].values()),
                state["review"],
            )
        return {"report": report}

    async def quick_node(state):
        with span("researcher", "agent"):
            return {"report": await quick_report(request, llm, rag, **tool_options)}

    async def clarify_node(state):
        return {"report": clarification_report(request, state["plan"])}

    async def direct_node(state):
        return {"report": await answer_direct(request, llm)}

    # 注册研究节点与快速、澄清分支。
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("quick", quick_node)
    graph.add_node("clarify", clarify_node)
    graph.add_node("direct", direct_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("writer", writer_node)

    # 连接运行顺序，并在审核之后设置分支。
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", lambda state: state["plan"].route,
                                {"direct": "direct", "rag": "quick", "research": "researcher", "clarify": "clarify"})
    graph.add_edge("direct", END)
    graph.add_edge("quick", END)
    graph.add_edge("clarify", END)
    graph.add_edge("researcher", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"researcher": "researcher", "writer": "writer"},
    )
    graph.add_edge("writer", END)

    return graph.compile()


def clarification_report(request, plan):
    return ResearchReport(question=request.question, status="needs_clarification", route="clarify",
                          route_reason=plan.reason, markdown=plan.clarification)


async def run_research(
    request: ResearchRequest,
    paper_importer=None,
) -> ResearchReport:

    if request.knowledge_base_id != "default":
        raise NotImplementedError("当前版本只支持默认知识库")

    warning_token = warnings.set([])
    trace_token = tool_calls.set([])
    store = None

    try:
        llm = LLMClient()

        # 直接回答，或没有历史记录的快速RAG，可以跳过Planner
        if request.mode == "direct" or (
            request.mode == "rag" and not request._history
        ):
            plan = ResearchPlan(
                objective=request.question,
                route=request.mode,
                reason="用户指定回答方式",
            )
        else:
            # Planner同时完成上下文理解、问题改写和任务规划
            with span("planner", "agent"):
                plan = await PlannerAgent(llm).run(request)

        set_route(plan.route)

        if plan.route == "clarify":
            report = clarification_report(request, plan)

        elif plan.route == "direct":
            with span("direct", "agent"):
                report = await answer_direct(request, llm)

        else:
            # 后续研究流程使用补全后的独立问题
            if request._history:
                request = request.model_copy(
                    update={"question": plan.objective.strip()}
                )

            store = VectorStore(user_id=request._user_id)

            graph = build_graph(
                request,
                llm,
                RAGPipeline(Embedder(), store),
                plan,
                paper_importer,
            )

            state = await graph.ainvoke({
                "results": {},
                "retry_round": 0,
            })

            report = state["report"]

        report.route = plan.route
        report.route_reason = plan.reason

        report.warnings = list(
            dict.fromkeys([*report.warnings, *(warnings.get() or [])])
        )

        report.tool_calls = list(tool_calls.get() or [])

        return report

    finally:
        warnings.reset(warning_token)
        tool_calls.reset(trace_token)

        if store is not None:
            store.client.close()
