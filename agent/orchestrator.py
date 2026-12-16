import asyncio
import re

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from agent.llm import LLMClient
from agent.planner.agent import PlannerAgent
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


def build_graph(request: ResearchRequest, llm: LLMClient, rag: RAGPipeline):
    planner = PlannerAgent(llm)
    researcher = ResearcherAgent(llm, rag)
    reviewer = ReviewerAgent(llm)
    writer = WriterAgent(llm)

    semaphore = asyncio.Semaphore(3)

    async def planner_node(state: ResearchState):
        print("Planner：正在生成研究计划")
        return {"plan": await planner.run(request)}

    async def research_one(task: ResearchTask):
        async with semaphore:
            return await researcher.run(task)

    async def researcher_node(state: ResearchState):
        tasks = state["plan"].tasks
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

        stage = "首次研究" if retry_round == 0 else f"第 {retry_round} 轮补查"
        print(f"Researcher：{stage}，处理 {len(tasks)} 个任务")

        # 同时最多执行三个任务；失败时取消并等待其他任务退出。
        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(research_one(task))
                for task in tasks
            ]

        # 补查结果替换同一个任务的旧结果，其他任务继续保留。
        results = state["results"].copy()
        for job in jobs:
            result = job.result()
            results[result.task_id] = result

        return {"results": results, "retry_round": retry_round}

    async def reviewer_node(state: ResearchState):
        review = await reviewer.run(
            state["plan"],
            list(state["results"].values()),
            can_retry=state["retry_round"] < request.max_review_rounds,
        )
        print(f"Reviewer：{review.decision}")
        return {"review": review}

    def route_after_review(state: ResearchState):
        if state["review"].decision == "research_again":
            return "researcher"
        return "writer"

    async def writer_node(state: ResearchState):
        print("Writer：正在生成报告")
        report = await writer.run(
            request,
            state["plan"],
            list(state["results"].values()),
            state["review"],
        )
        return {"report": report}

    # 注册四个节点。
    graph = StateGraph(ResearchState)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("writer", writer_node)

    # 连接运行顺序，并在审核之后设置分支。
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"researcher": "researcher", "writer": "writer"},
    )
    graph.add_edge("writer", END)

    return graph.compile()


async def run_research(request: ResearchRequest) -> ResearchReport:
    if request.use_web or request.knowledge_base_id != "default":
        raise NotImplementedError("当前版本只支持默认的本地知识库")

    store = VectorStore()

    try:
        rag = RAGPipeline(Embedder(), store)
        graph = build_graph(request, LLMClient(), rag)

        final_state = await graph.ainvoke({
            "results": {},
            "retry_round": 0,
        })

        return final_state["report"]
    finally:
        store.client.close()


if __name__ == "__main__":
    async def main():
        request = ResearchRequest(
            question=(
                "根据已入库论文，解释贫瘠高原（barren plateaus）的含义，"
                "以及它会怎样影响变分量子算法的训练。"
                "请给出资料引用和 PDF 页码。"
            ),
            max_subtasks=2,
            max_review_rounds=1,
        )

        report = await run_research(request)

        print(f"\n报告状态：{report.status}\n")
        print(report.markdown)

    asyncio.run(main())