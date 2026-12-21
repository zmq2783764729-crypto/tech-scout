"""在独立评测进程内记录真实调用。只观察模型用量和召回结果，不替换模型输出。"""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
import traceback
from unittest.mock import patch

from openai.resources.chat.completions import AsyncCompletions
from openai.resources.embeddings import AsyncEmbeddings

from agent.llm import LLMClient
from agent.orchestrator import build_graph
from agent.rag.answer import answer
from agent.rag.pipeline import RAGPipeline
from agent.schemas import ResearchRequest


@contextmanager
def count_usage():
    usage = {"llm": [], "embedding": []}

    def track(create, category):
        async def measured(*args, **kwargs):
            calls = usage[category]
            index = len(calls)
            calls.append(None)
            response = await create(*args, **kwargs)
            calls[index] = getattr(getattr(response, "usage", None), "total_tokens", None)
            return response
        return measured

    with (
        patch.object(AsyncCompletions, "create", track(AsyncCompletions.create, "llm")),
        patch.object(AsyncEmbeddings, "create", track(AsyncEmbeddings.create, "embedding")),
    ):
        yield usage


class MeasuredRAG(RAGPipeline):
    def __init__(self, embedder, store):
        super().__init__(embedder, store)
        self.queries = []
        self.hits = {}

    async def retrieve(self, query, top_k=5):
        hits = await super().retrieve(query, top_k=top_k)
        ids = [hit.evidence_id for hit in hits]
        self.queries.append({"query": query, "top_k": top_k, "ids": ids})
        self.hits.update((hit.evidence_id, hit) for hit in hits)
        return hits


async def run_route(question, route, rag):
    if route == "retrieve":
        await rag.retrieve(question, top_k=3)
        return "", "retrieved"
    if route == "rag":
        result = await answer(question, rag)
        # 来源清单包含全部候选，不参与正文引用统计。
        return result.partition("\n\n本次检索资料：\n")[0], "answered"
    request = ResearchRequest(question=question, mode="research", max_subtasks=3, max_review_rounds=1)
    graph = build_graph(request, LLMClient(), rag)
    state = await graph.ainvoke({"results": {}, "retry_round": 0})
    report = state["report"]
    return report.markdown.partition("\n\n## 资料来源\n")[0], report.status


def error_label(error):
    """只记录异常类别、状态码和项目内出错位置，避免日志包含上游响应或凭据。"""
    if isinstance(error, ExceptionGroup):
        return error_label(error.exceptions[0])
    code = getattr(error, "status_code", None)
    label = type(error).__name__ + (f" (HTTP {code})" if code else "")
    agent_dir = Path(__file__).resolve().parents[1] / "agent"
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        path = Path(frame.filename)
        if path.is_relative_to(agent_dir):
            return f"{label} @ {path.relative_to(agent_dir).as_posix()}:{frame.lineno}"
    return label


async def measure(case, route, embedder, store):
    rag = MeasuredRAG(embedder, store)
    start = perf_counter()
    row = {"case": case.model_dump(), "route": route}
    with count_usage() as usage:
        try:
            row["body"], row["status"] = await run_route(case.question, route, rag)
        except Exception as exc:
            row["error"] = error_label(exc)
    row["seconds"] = round(perf_counter() - start, 2)
    row["queries"] = rag.queries
    row["evidence"] = {key: value.model_dump() for key, value in rag.hits.items()}
    for kind, calls in usage.items():
        row[kind + "_calls"] = len(calls)
        row[kind + "_tokens"] = None if None in calls else sum(calls)
    return row
